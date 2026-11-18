//! Caller-selected bounds for source expansion before semantic graph allocation.
//! Source mappings opt in only when these dimensions bound their graph builder.

use crate::{DecoderPlan, DecoderWorkload, ModelError};
use serde_json::Value;

/// Opt-in metadata bounds; these do not authenticate the source or provide a
/// counter reservation. The compiler frontend must keep its real owner/charge.
#[derive(Clone, Copy, Debug)]
pub struct ConfigLowererLimits {
    pub max_operations_per_phase: usize,
    pub max_string_bytes: usize,
    pub max_attribute_nodes: usize,
    pub max_retained_strings: usize,
    pub max_factory_bytes: usize,
}

/// A quotation of the actual registered source factory, borrowing its immutable
/// configuration. Cannot be rebound to a different document or workload. It is
/// NOT a source certificate or an allocation permit. Legacy byte lowering is
/// unchanged; an owning frontend reserves before calling `construct`.
pub struct ConfigLowererQuote<'a> {
    document: &'a Value,
    workload: DecoderWorkload,
    lower: fn(&Value, DecoderWorkload) -> Result<DecoderPlan, ModelError>,
    metadata: SourceMetadataEstimate,
    factory_bytes: usize,
    representation: Option<(super::source_mappings::RepresentationRecipe, HeadWidth, ReadoutContract)>,
    serialized_census: Option<crate::config_census::CensusCallback>,
}

/// Dormant quote-bound activation facts, not validation or factory permission.
/// Only DefiniteSiluMismatch identifies a refusal; every other outcome leaves
/// semantic acceptance and diagnostic precedence entirely unresolved.
#[allow(dead_code)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum NativeActivationRefusal {
    UnsupportedProfile,
    MissingActivation,
    NonStringActivation,
    NoMismatch,
    DefiniteSiluMismatch,
}

// Whole-item syntax specialization: no runtime policy, wrapper, or error adapter.
macro_rules! define_config_lowerer_new {
    ($lifetime:lifetime, $name:ident, $error:ident, $select:ident, $metadata:ident, $reject:ident) => {
    pub fn $name(
        document: &$lifetime Value,
        workload: DecoderWorkload,
        expansion: DecoderExpansionBudget,
        limits: ConfigLowererLimits,
    ) -> Result<Self, $error> {
        let (lower, representation, serialized_census) =
            super::source_mappings::$select(document, workload, expansion)?;
        let metadata = expansion.$metadata(
            document,
            workload,
            limits.max_operations_per_phase,
            limits.max_string_bytes,
            limits.max_attribute_nodes,
            limits.max_retained_strings,
        )?;
        // Real existing document, not caller-reported baseline/capacity. Original
        // source backing is retained/charged by the caller; these are EXTRA copy
        // and canonicalization allowances under the registered closed builders.
        let source_bytes =
            crate::owned_backing::checked_json_backing_bytes(document, limits.max_factory_bytes)
                .map_err(|_| $reject())?;
        let operations = metadata
            .operations_per_phase
            .checked_mul(2)
            .ok_or_else($reject)?;
        let states = metadata
            .states_per_phase
            .checked_mul(4)
            .ok_or_else($reject)?;
        // Validation retains available IDs/shapes and input/output state indexes.
        // Reuse the shared opaque-node policy, not an assumed private std layout.
        let validation_entries = operations
            .checked_mul(4)
            .and_then(|n| states.checked_mul(4).and_then(|s| n.checked_add(s)))
            .and_then(|n| n.checked_add(32))
            .ok_or_else($reject)?;
        let node = crate::owned_backing::checked_tree_node_bytes::<(String, Vec<u64>)>()
            .map_err(|_| $reject())?;
        let validation = validation_entries.checked_mul(node).ok_or_else($reject)?;
        // Both phase results overlap. An additional full builder envelope covers
        // reallocating Vec/string backing while its prior allocation still lives;
        // four source envelopes cover typed config + Value/canonical temporaries.
        // This is logical owner admission, not allocator overhead/stack/RSS.
        let factory_bytes = metadata
            .retained_metadata_bytes
            .checked_mul(2)
            .and_then(|n| source_bytes.checked_mul(4).and_then(|s| n.checked_add(s)))
            .and_then(|n| n.checked_add(validation))
            .and_then(|n| n.checked_add(std::mem::size_of::<DecoderPlan>()))
            .ok_or_else($reject)?;
        if factory_bytes > limits.max_factory_bytes {
            return Err($reject());
        }
        Ok(Self {
            document,
            workload,
            lower,
            metadata,
            factory_bytes,
            representation,
            serialized_census,
        })
    }
    };
}

impl<'a> ConfigLowererQuote<'a> {
    define_config_lowerer_new!('a, new, ModelError, admitted_representation_lowerer,
        preflight_metadata, rejected);
    define_config_lowerer_new!('a, new_bounded, SourceQuoteRefusal, admitted_representation_lowerer_bounded,
        preflight_metadata_bounded, rejected_fixed);

    pub fn metadata(&self) -> SourceMetadataEstimate {
        self.metadata
    }
    pub fn factory_bytes(&self) -> usize {
        self.factory_bytes
    }

    /// Private, inactive typed-SERIALIZED facts for this quote's retained source
    /// and selected constructor. No allocation allowance or factory invocation.
    /// Supported SUCCESS avoids owned typed config, serialized DOM, key lists
    /// and output buffers. Malformed scalar Serde decoding MAY allocate diagnostics
    /// before fixed CensusError; ERROR/UNWIND allocation envelope is unqualified.
    /// Not all-outcome allocation-free or pre-admission/funding authority; failure
    /// funding blocks future active entry. Unsupported None grants no admission.
    /// Adding the pointer changes compiled containing layouts; it does not close
    /// C_entry/quote-control funding or A/R/D, and H64 remains qualified/unscaled.
    #[allow(dead_code)]
    pub(crate) fn serialized_source_census(&self)
        -> Result<Option<crate::config_census::TypedSerializedCensus>, crate::config_census::CensusError> {
        match self.serialized_census {
            Some(census) => census(self.document),
            None => Ok(None),
        }
    }

    /// Exact selected-constructor and absent/null scaling profile shared by the
    /// dormant native queries. No scalar decoding, census or factory invocation.
    fn has_native_success_unscaled_profile(&self) -> bool {
        // Bind to the retained selected recipe's complete current profile, not
        // arbitrary metadata flags or a newly registered family/adapter.
        match self.representation {
            Some((super::source_mappings::RepresentationRecipe::SharedDenseUnscaled {
                qk_norm: false, attention_bias: true, epsilon_default: None,
                family: "qwen2", adapter: "pllm.qwen2.v1",
            }, HeadWidth::HiddenPerHead, ReadoutContract::LastToken)) |
            Some((super::source_mappings::RepresentationRecipe::SharedDenseUnscaled {
                qk_norm: true, attention_bias: false, epsilon_default: None,
                family: "qwen3", adapter: "pllm.qwen3.v1",
            }, HeadWidth::SourceField, ReadoutContract::LastToken)) |
            Some((super::source_mappings::RepresentationRecipe::SharedDenseUnscaled {
                qk_norm: false, attention_bias: false, epsilon_default: Some("0.000001"),
                family: "llama", adapter: "pllm.dense_gated_decoder.v1",
            }, HeadWidth::HiddenPerHead, ReadoutContract::LastToken)) => {}
            _ => return false,
        }
        !self.document.get("rope_scaling").is_some_and(|value| !value.is_null())
    }

    /// Inactive refusal leaf borrowing this quote's immutable source. Reports
    /// only an explicit string unequal to exact "silu" in the pinned native
    /// unscaled profile. Missing/non-string (including null) are separate facts,
    /// not refusals here; no defaulting, normalization or typed decoding occurs.
    /// No census, diagnostics, allocation, factory or graph construction. Neither
    /// NoMismatch nor any other non-refusal grants factory permission; this is
    /// not general validation and makes no claim about diagnostic precedence or
    /// the error/unwind allocation envelope. No production caller activates it.
    #[allow(dead_code)]
    pub(crate) fn native_activation_refusal(&self) -> NativeActivationRefusal {
        if !self.has_native_success_unscaled_profile() {
            return NativeActivationRefusal::UnsupportedProfile;
        }
        match self.document.get("hidden_act") {
            None => NativeActivationRefusal::MissingActivation,
            Some(Value::String(value)) if value == "silu" => NativeActivationRefusal::NoMismatch,
            Some(Value::String(_)) => NativeActivationRefusal::DefiniteSiluMismatch,
            Some(_) => NativeActivationRefusal::NonStringActivation,
        }
    }

    /// Inactive, unfunded descriptor of modeled successful native EXTRA data
    /// backing for the three pinned unscaled registered constructors. Not total
    /// memory, pre-admission authority, a reservation, or a source-guard change.
    /// R/A describe retained/overlapping typed config; D describes its digest
    /// workspace. B/BB/W retain their existing distinct horizons (BB includes B;
    /// W excludes B). Return max(A, R+D, R+64+BB, R+64+B+W), checking all candidates.
    /// Header 64 and SortHeap0 (root fields <= 21) are qualified profile facts,
    /// not caller-selected layouts or general future-registration contracts.
    /// Excludes original DOM C (`factory_bytes` is NOT C), quote/control funding,
    /// malformed-scalar/error/unwind allocation, stack, allocator and Python
    /// destination. Failure funding/C_entry remain blockers to active entry;
    /// unsupported None grants no admission or zero-byte allowance.
    #[allow(dead_code)]
    pub(crate) fn native_success_extra_data_bytes(&self) -> Result<Option<usize>, ModelError> {
        if !self.has_native_success_unscaled_profile() {
            return Ok(None);
        }
        let Some(census) = self.serialized_source_census().map_err(|_| rejected())? else {
            return Ok(None);
        };
        let Some(digest) = native_success_digest_workspace_bytes(census)? else {
            return Ok(None);
        };
        let (retained, overlap) = native_success_typed_retention_bytes(census)?;
        let Some(backing) = self.representation_retained_bytes()? else { return Ok(None); };
        let Some(builder) = self.representation_builder_backing_bytes()? else { return Ok(None); };
        let Some(validation) = self.representation_validation_workspace_bytes()? else { return Ok(None); };
        native_success_extra_data_bytes(retained, overlap, digest, backing, builder, validation).map(Some)
    }

    /// Descriptive structural data in [prefill, decode] order, not a byte quote,
    /// reservation, authority or permission. None means unsupported, never zero.
    /// Uses only retained immutable source/selection and scalar geometry; does
    /// not invoke the factory or allocate graphs, IDs or per-layer collections.
    pub fn representation_counts(
        &self,
    ) -> Result<Option<[SourcePhaseRepresentationCounts; 2]>, ModelError> {
        let Some((recipe, width, readout)) = self.representation else {
            return Ok(None);
        };
        // Even a recognized scaling spelling is outside this unscaled recipe.
        if self.document.get("rope_scaling").is_some_and(|value| !value.is_null()) {
            return Ok(None);
        }
        let summary = dense_scalar_summary(self.document, self.workload, width, readout)
            .map_err(|_| rejected())?;
        let layers = usize::try_from(summary.layers).map_err(|_| rejected())?;
        match recipe {
            super::source_mappings::RepresentationRecipe::SharedDenseUnscaled { qk_norm, .. } =>
                shared_dense_representation_counts(layers, qk_norm).map(Some),
        }
    }

    /// Logical UTF-8 payload bounds only, in [prefill, decode] order. Caller-made
    /// values confer no authority. None is unsupported, never a zero allowance.
    /// No factory, graph, formatted path or per-layer allocation is performed.
    pub fn representation_string_bounds(
        &self,
    ) -> Result<Option<SourceRepresentationStringBounds>, ModelError> {
        let Some((recipe, width, readout)) = self.representation else {
            return Ok(None);
        };
        if self.document.get("rope_scaling").is_some_and(|value| !value.is_null()) {
            return Ok(None);
        }
        let summary = dense_scalar_summary(self.document, self.workload, width, readout)
            .map_err(|_| rejected())?;
        let layers = u32::try_from(summary.layers).map_err(|_| rejected())?;
        match recipe {
            super::source_mappings::RepresentationRecipe::SharedDenseUnscaled {
                qk_norm, attention_bias, epsilon_default, family, adapter,
            } => {
                let epsilon = match self.document.get("rms_norm_eps") {
                    None => match epsilon_default {
                        Some(value) => value.len(),
                        None => return Ok(None),
                    },
                    Some(Value::String(value)) => value.len(),
                    Some(Value::Number(value)) => number_display_bytes(value)?,
                    _ => return Ok(None),
                };
                shared_dense_representation_string_bounds(
                    layers, qk_norm, attention_bias, epsilon, family, adapter,
                ).map(Some)
            }
        }
    }

    /// Inline plan plus current reported retained backing and the shared modeled
    /// BTree allowance. Supported only for the CURRENT registered unscaled shared
    /// emitter, Rust 1.85.1 and serde_json 1.0.151's default scalar Number/BTree
    /// implementation; not arbitrary constructed plans or future recipes.
    ///
    /// Emitted operation/state vectors are push-only; each nonempty vector has
    /// length >= 2. For these compiled types (size >= 2), capacity <= 2 * length:
    /// growth starts at 4 slots for sizes 2..=1024 and 1 slot for larger types.
    /// Dimension vecs are fixed/clone-exact; input-reference trusted-length map
    /// collect is exact. str/String clones copy LEN. json! to_value serialize_str
    /// calls to_owned, discarding formatted strings' spare capacity. Top strings
    /// are copies, the digest is cloned, and transformations Vec is empty.
    /// Inline graph headers already live in DecoderPlan; operation/state/map
    /// heads live in their charged arrays/nodes. Entries + objects dominates the
    /// census's nested/empty-object node allowance. Sizes use compiled types,
    /// not hardcoded ABI sizes. Builder temporary strings are NOT retained here.
    ///
    /// Not allocator usable bytes, allocator metadata, RSS, whole-factory peak,
    /// admission authority or numeric acceptance. Outer typed config, digest
    /// preparation, builder overlap, validation and canonical/Python copy funding
    /// remain outside. No runtime guard is released or changed. Like the reused
    /// lazy queries, unsupported means None; no factory is invoked.
    pub fn representation_retained_bytes(&self) -> Result<Option<usize>, ModelError> {
        let Some(counts) = self.representation_counts()? else {
            return Ok(None);
        };
        let Some(strings) = self.representation_string_bounds()? else {
            return Ok(None);
        };
        let node = crate::owned_backing::checked_tree_node_bytes::<(String, Value)>()
            .map_err(|_| rejected())?;
        string_byte_sum(&[
            std::mem::size_of::<DecoderPlan>(),
            strings.top_level_payload_bytes,
            representation_phase_retained_bytes(counts[0], strings.phase_payload_bytes[0], node)?,
            representation_phase_retained_bytes(counts[1], strings.phase_payload_bytes[1], node)?,
        ]).map(Some)
    }

    /// Inline plan plus MODELED retained/temporary heap backing during shared
    /// graph construction, AFTER outer config/digest preparation and BEFORE
    /// validation. This extends `representation_retained_bytes` (B), under its
    /// same current Rust 1.85.1 / serde_json recipe assumptions, by
    /// B + 3*T + 8*54 + 29*sizeof(u64) + A, where T is the existing builder
    /// temporary payload bound. A is the largest operation/state array's eventual
    /// length times its compiled element size; state counts include BOTH vectors.
    ///
    /// Source proof: these fixed plain-str/u32 format templates start with zero,
    /// literal, or twice-literal capacity <= 2*final length L. Byte RawVec growth
    /// is max(2*old, required, 8); at growth old < required <= L, so current plus
    /// old backing <= 3*L + 8. Temporary inventory is 35 identifiers, 2+2*q norm
    /// paths, seven stems, seven weights and 3*b biases: 51+2*q+3*b <= 54 for
    /// the explicitly supported recipes below (NOT future q=b=1, which is 56).
    /// Seven outer shape vecs own 26 u64 slots; one local shape adds three.
    /// Only one operation/state Vec can reallocate at a time: its old capacity
    /// is below eventual count, and B already pays its new backing. Hence A.
    /// Unique attribute keys <= 8 and the three-entry nested attention_domain
    /// is built/moved, never wholesale cloned. Copied keys/strings/inputs/shapes,
    /// including a not-yet-inserted operation, occupy eventual B; source format
    /// buffers are in T. Epsilon borrows the excluded outer config.
    ///
    /// Excludes transient stack headers/full machine stack, allocator internals
    /// and usable bytes, outer document/config/digest, validation, canonical and
    /// Python/control funding. NOT a measured or whole-factory peak, reservation,
    /// admission authority, or numeric acceptance. No factory, layer loop, graph
    /// allocation, caller layout, or runtime guard change. Unsupported is None.
    pub fn representation_builder_backing_bytes(&self) -> Result<Option<usize>, ModelError> {
        // Bind to the actual closed representation recipe, not source flags or
        // the broader legacy metadata contract. A future combined recipe must
        // receive its own temporary inventory before this query can support it.
        match self.representation {
            Some((super::source_mappings::RepresentationRecipe::SharedDenseUnscaled {
                qk_norm: false, attention_bias: true, ..
            }, _, _)) |
            Some((super::source_mappings::RepresentationRecipe::SharedDenseUnscaled {
                qk_norm: true, attention_bias: false, ..
            }, _, _)) |
            Some((super::source_mappings::RepresentationRecipe::SharedDenseUnscaled {
                qk_norm: false, attention_bias: false, ..
            }, _, _)) => {}
            _ => return Ok(None),
        }
        let Some(retained) = self.representation_retained_bytes()? else {
            return Ok(None);
        };
        let Some(strings) = self.representation_string_bounds()? else {
            return Ok(None);
        };
        let Some(counts) = self.representation_counts()? else {
            return Ok(None);
        };
        representation_builder_backing_bytes(
            retained, strings.builder_temporary_payload_bytes, counts,
        ).map(Some)
    }

    /// MODELED successful-validation heap workspace for the current registered
    /// unscaled shared recipe, Rust 1.85.1 and the retained query's serde_json
    /// assumptions. This is EXTRA workspace, excluding existing plan backing B.
    /// No factory, graph/layer walk, caller layout, or runtime guard change.
    /// Unsupported selections (including future combined Q/K-norm + bias) are
    /// None, never a zero allowance. Numeric acceptance remains with validation.
    ///
    /// Per phase let O = operations, R = input+output state records, D = operation
    /// plus state dimension SLOTS, E = attribute entries, J = attribute objects,
    /// S = phase string payload BYTES, d = maximum layer-index decimal digits.
    /// Z(n) = 2*n+1 bounds bulk construction and incremental BTree split overlap.
    /// NA/NH/NK/NT/NU/NV are shared checked node allowances for, respectively,
    /// (String,()), (String,Vec<u64>), ((Option<u64>,StateKind),()),
    /// ((Option<u64>,StateKind),(Vec<u64>,u64)), (u64,()), (String,Value).
    /// Fieldless Copy StateKind and internal set-value ZSTs add no heap backing.
    /// With U = sizeof(u64), H = sizeof(String), the complete formula is:
    ///
    /// G = [Z(O+R+4)+2*Z(R)]*NA + Z(O+R)*NH + 2*Z(R)*NK
    ///     + 3*S + 2*D*U + 4*H + 69;
    /// T = Z(R)*NT + D*U;
    /// L = 2*max(4,2*O)*U + max(O,48)*U + Z(O)*NU;
    /// F = 48*d+1754; P = 4*sizeof(&ModelOperation);
    /// Ctail = (2*E+J)*NV + S + D*U; Jtail = 23*NV+239.
    /// W = S_prefill + S_decode + sum_phases(G+T+L+F+P+Ctail+Jtail).
    /// Every intermediate is checked; none of these terms is optional funding.
    ///
    /// Source proof (lib.rs): graph validation's collections (2377-2445) are
    /// incremental except four initial TrustedLen String entries, paid by 4*H
    /// and 69 literal bytes. State-ID clones <= 3, operation-ID clones <= 2 and
    /// output clones <= 1 are covered by 3*S. Shape-map D plus local original
    /// LastToken rank-three clone before axis removal (2991) fit extra D. Other
    /// reachable helpers borrow or use inline data; Permute/Slice are unreachable
    /// and the registered Q30 rotary check short-circuits. Input references borrow.
    /// Transition maps coexist for both phases (3459-3460,4508), paid by both T.
    /// Layer filtered collect (3590) has incoming <= O, capacity <= max(4,2*O);
    /// old+new backing <= twice that, sort scratch <= max(O,48) u64 slots, and
    /// its bulk set is covered by Z(O). Sixteen format sites (3962,4172-4290,
    /// 4335,4361-4362) have total length <= 16*d+542, maximum <= d+45.
    /// Summing 3*length+8 gives F (the literal total is 542, NOT 642).
    /// Two MLP references have Vec capacity four, paid by P. Tail checks clone
    /// three distinct attributes/four shapes (4497-4504); on success their flat
    /// coexistence fits Ctail. Tail JSON objects with 6+2+2 entries (4456-4464,
    /// 4487,4490) fit 23*NV; keys and strings total <= 239 bytes, using longest
    /// head path model.embed_tokens.weight. Phase SUM covers first contract
    /// through second and both maps; epsilon copy <= S_prefill+S_decode, and
    /// f64 parsing adds no auxiliary heap backing.
    ///
    /// Excludes stack, allocator usable bytes/internals, error unwinding, builder
    /// and canonical work, quote/control and outer config/Python funding. NOT a
    /// measured/whole peak, admission authority, reservation, or entryguard claim.
    pub fn representation_validation_workspace_bytes(&self) -> Result<Option<usize>, ModelError> {
        // Match the recipe directly: builder's getter is a different horizon.
        match self.representation {
            Some((super::source_mappings::RepresentationRecipe::SharedDenseUnscaled {
                qk_norm: false, attention_bias: true, ..
            }, _, _)) |
            Some((super::source_mappings::RepresentationRecipe::SharedDenseUnscaled {
                qk_norm: true, attention_bias: false, ..
            }, _, _)) |
            Some((super::source_mappings::RepresentationRecipe::SharedDenseUnscaled {
                qk_norm: false, attention_bias: false, ..
            }, _, _)) => {}
            _ => return Ok(None),
        }
        let Some(counts) = self.representation_counts()? else {
            return Ok(None);
        };
        let Some(strings) = self.representation_string_bounds()? else {
            return Ok(None);
        };
        let digits = representation_layer_index_digits(field(self.document, "num_hidden_layers")?)?;
        representation_validation_workspace_bytes(counts, strings.phase_payload_bytes, digits).map(Some)
    }

    /// Must run inside the frontend's already retained real reservation. This
    /// invokes the original semantic factory; no serialized plan/DTO surrogate.
    pub fn construct(self) -> Result<DecoderPlan, ModelError> {
        #[cfg(test)]
        FACTORY_ATTEMPTS.with(|n| n.set(n.get() + 1));
        (self.lower)(self.document, self.workload)
    }
}

/// Exact structural cardinalities for one supported phase, not storage sizes.
/// Dimensions count shape slots, not tensor elements. Repeated input/state
/// references count separately. Attribute JSON roots, nested objects, nulls and
/// scalars are nodes; keys are not. Entries include nested object key/value pairs.
/// Excludes plan/schema JSON, string bytes, capacities, builder temporaries and
/// tensor backing. No existing factory-byte formula is certified by these data.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SourcePhaseRepresentationCounts {
    pub operations: usize,
    pub operation_dimension_slots: usize,
    pub input_references: usize,
    pub state_records: usize,
    pub state_dimension_slots: usize,
    pub attribute_nodes: usize,
    pub attribute_objects: usize,
    pub attribute_entries: usize,
    pub max_rank: usize,
}

fn shared_dense_representation_counts(
    layers: usize,
    qk_norm: bool,
) -> Result<[SourcePhaseRepresentationCounts; 2], ModelError> {
    let q = usize::from(qk_norm);
    let count = |per_layer: usize, fixed: usize| {
        layers.checked_mul(per_layer).and_then(|n| n.checked_add(fixed)).ok_or_else(rejected)
    };
    let prefill = SourcePhaseRepresentationCounts {
        operations: count(28 + 2 * q, 6)?,
        operation_dimension_slots: count(98 + 8 * q, 13)?,
        input_references: count(48 + 2 * q, 7)?,
        state_records: count(2, 0)?,
        state_dimension_slots: count(8, 0)?,
        attribute_nodes: count(106 + 8 * q, 23)?,
        attribute_objects: count(30 + 2 * q, 6)?,
        attribute_entries: count(78 + 6 * q, 17)?,
        max_rank: 4,
    };
    let decode = SourcePhaseRepresentationCounts {
        input_references: count(50 + 2 * q, 6)?,
        state_records: count(4, 0)?,
        state_dimension_slots: count(16, 0)?,
        attribute_nodes: count(106 + 8 * q, 21)?,
        attribute_entries: count(78 + 6 * q, 15)?,
        ..prefill
    };
    Ok([prefill, decode])
}

/// Descriptive logical String lengths, not capacities or an admission quote.
/// Key owners are the existing representation counts' attribute_entries. The
/// logical envelope is top_level + both phases + one active builder temporary.
/// Excludes Vec/String capacities, serialization fields/enums/escaping, canonical
/// output peak/Python destination lifetime, source DOM baseline, formatter
/// workspace, allocator and stack. Does not certify whole-factory, storage,
/// transfer or admission bounds, and is not wired to the runtime memory guard.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SourceRepresentationStringBounds {
    pub phase_payload_bytes: [usize; 2],
    pub attribute_key_bytes: [usize; 2],
    pub attribute_value_bytes: [usize; 2],
    pub attribute_value_string_owners: [usize; 2],
    pub identifier_string_owners: [usize; 2],
    pub top_level_payload_bytes: usize,
    pub builder_temporary_payload_bytes: usize,
}

/// Only write_str byte accumulation is checked here. Formatter internals have
/// no workspace/allocation qualification. Match decimal_string's Number Display.
struct StringByteCounter(usize);

impl std::fmt::Write for StringByteCounter {
    fn write_str(&mut self, value: &str) -> std::fmt::Result {
        self.0 = self.0.checked_add(value.len()).ok_or(std::fmt::Error)?;
        Ok(())
    }
}

fn number_display_bytes(value: &serde_json::Number) -> Result<usize, ModelError> {
    let mut counter = StringByteCounter(0);
    std::fmt::write(&mut counter, format_args!("{value}")).map_err(|_| rejected())?;
    Ok(counter.0)
}

fn string_byte_sum(parts: &[usize]) -> Result<usize, ModelError> {
    parts.iter().try_fold(0usize, |sum, part| sum.checked_add(*part).ok_or_else(rejected))
}

fn string_literal_bytes(parts: &[&str]) -> Result<usize, ModelError> {
    parts.iter().try_fold(0usize, |sum, part| sum.checked_add(part.len()).ok_or_else(rejected))
}

fn string_byte_product(a: usize, b: usize) -> Result<usize, ModelError> {
    a.checked_mul(b).ok_or_else(rejected)
}

fn representation_phase_retained_bytes(
    counts: SourcePhaseRepresentationCounts,
    string_payload: usize,
    node_bytes: usize,
) -> Result<usize, ModelError> {
    let dimensions = string_byte_sum(&[
        counts.operation_dimension_slots, counts.state_dimension_slots,
    ])?;
    let nodes = string_byte_sum(&[counts.attribute_entries, counts.attribute_objects])?;
    string_byte_sum(&[
        string_byte_product(string_byte_product(2, counts.operations)?, std::mem::size_of::<crate::ModelOperation>())?,
        string_byte_product(counts.input_references, std::mem::size_of::<String>())?,
        string_byte_product(string_byte_product(2, counts.state_records)?, std::mem::size_of::<crate::StateTensor>())?,
        string_byte_product(dimensions, std::mem::size_of::<u64>())?,
        string_byte_product(nodes, node_bytes)?,
        string_payload,
    ])
}

fn representation_builder_backing_bytes(
    retained: usize,
    temporary_payload: usize,
    counts: [SourcePhaseRepresentationCounts; 2],
) -> Result<usize, ModelError> {
    let old_array = [
        string_byte_product(counts[0].operations, std::mem::size_of::<crate::ModelOperation>())?,
        string_byte_product(counts[1].operations, std::mem::size_of::<crate::ModelOperation>())?,
        string_byte_product(counts[0].state_records, std::mem::size_of::<crate::StateTensor>())?,
        string_byte_product(counts[1].state_records, std::mem::size_of::<crate::StateTensor>())?,
    ].into_iter().max().unwrap_or(0);
    string_byte_sum(&[
        retained,
        string_byte_product(3, temporary_payload)?,
        string_byte_product(8, 54)?,
        string_byte_product(29, std::mem::size_of::<u64>())?,
        old_array,
    ])
}

// S counts both disjoint payload classes; k counts list strings once, NOT again
// through the census's inclusive string_values counter. Vec growth q is zero
// for an empty list, otherwise max(4,2*a), using compiled String header size.
fn native_success_typed_retention_bytes(
    census: crate::config_census::TypedSerializedCensus,
) -> Result<(usize, usize), ModelError> {
    let a = census.list_elements;
    let s = string_byte_sum(&[census.scalar_string_payload_bytes, census.list_string_payload_bytes])?;
    let k = string_byte_sum(&[census.scalar_string_values, a])?;
    let q = if a == 0 { 0 } else { string_byte_product(2, a)?.max(4) };
    let vector = string_byte_product(q, std::mem::size_of::<String>())?;
    let strings = string_byte_sum(&[s, string_byte_product(8, k)?])?;
    let retained = string_byte_sum(&[strings, vector])?;
    let overlap = string_byte_sum(&[strings, string_byte_product(2, vector)?])?;
    Ok((retained, overlap))
}

// Successful serde -> Value -> canonical bytes workspace only. Root <= 21 pins
// SortHeap0. Tree policy and inline slot sizes are shared/compiled, not supplied
// by a caller. Every candidate (including non-winning ones) must remain checked.
fn native_success_digest_workspace_bytes(
    census: crate::config_census::TypedSerializedCensus,
) -> Result<Option<usize>, ModelError> {
    let n = census.root_fields;
    if n > 21 { return Ok(None); }
    let node = crate::owned_backing::checked_tree_node_bytes::<(String, Value)>()
        .map_err(|_| rejected())?;
    let sd = string_byte_sum(&[census.key_utf8_bytes,
        census.scalar_string_payload_bytes, census.list_string_payload_bytes])?;
    let array = string_byte_product(census.list_elements, std::mem::size_of::<Value>())?;
    let value = string_byte_sum(&[sd, array, string_byte_product(n, node)?])?;
    let value_peak = string_byte_sum(&[sd, array,
        string_byte_product(validation_workspace_node_count(n)?, node)?])?;
    let q = string_byte_product(2, census.encoded_len)?.max(8);
    let q_peak = string_byte_sum(&[q, census.encoded_len])?;
    let entries = string_byte_product(n.max(4), std::mem::size_of::<(&String, &Value)>())?;
    let escaped = if census.max_token_bytes <= 128 { 128 }
        else { string_byte_product(3, census.max_token_bytes)? };
    let numeric = census.max_numeric_rendered_bytes.max(8);
    native_success_digest_peak_bytes(value_peak, value, entries, q, q_peak, escaped.max(numeric)).map(Some)
}

fn native_success_digest_peak_bytes(
    value_peak: usize,
    value: usize,
    entries: usize,
    q: usize,
    q_peak: usize,
    scratch: usize,
) -> Result<usize, ModelError> {
    let value_and_entries = string_byte_sum(&[value, 8, entries])?;
    let output_overlap = string_byte_sum(&[value, entries, q_peak, scratch])?;
    let header_overlap = string_byte_sum(&[q, 64])?;
    Ok(value_peak.max(value_and_entries).max(output_overlap).max(header_overlap))
}

fn native_success_extra_data_bytes(
    retained: usize,
    overlap: usize,
    digest: usize,
    backing: usize,
    builder: usize,
    validation: usize,
) -> Result<usize, ModelError> {
    let digest_phase = string_byte_sum(&[retained, digest])?;
    let builder_phase = string_byte_sum(&[retained, 64, builder])?;
    let validation_phase = string_byte_sum(&[retained, 64, backing, validation])?;
    Ok(overlap.max(digest_phase).max(builder_phase).max(validation_phase))
}

fn representation_layer_index_digits(layers: u64) -> Result<usize, ModelError> {
    // Zero has no index; one digit is a safe overbound even for that private
    // helper input. Public queries inherit the positive registered layer domain.
    let mut last = layers.checked_sub(1).unwrap_or(0);
    let mut digits = 1usize;
    while last >= 10 {
        last /= 10;
        digits = string_byte_sum(&[digits, 1])?;
    }
    Ok(digits)
}

fn representation_validation_graph_workspace_bytes(
    counts: SourcePhaseRepresentationCounts,
    payload: usize,
) -> Result<usize, ModelError> {
    let na = crate::owned_backing::checked_tree_node_bytes::<(String, ())>().map_err(|_| rejected())?;
    let nh = crate::owned_backing::checked_tree_node_bytes::<(String, Vec<u64>)>().map_err(|_| rejected())?;
    let nk = crate::owned_backing::checked_tree_node_bytes::<((Option<u64>, crate::StateKind), ())>()
        .map_err(|_| rejected())?;
    let r = counts.state_records;
    let or = string_byte_sum(&[counts.operations, r])?;
    let dimensions = string_byte_sum(&[counts.operation_dimension_slots, counts.state_dimension_slots])?;
    let twice_zr = string_byte_product(2, validation_workspace_node_count(r)?)?;
    string_byte_sum(&[
        string_byte_product(string_byte_sum(&[
            validation_workspace_node_count(string_byte_sum(&[or, 4])?)?, twice_zr,
        ])?, na)?,
        string_byte_product(validation_workspace_node_count(or)?, nh)?,
        string_byte_product(twice_zr, nk)?,
        string_byte_product(3, payload)?,
        string_byte_product(string_byte_product(2, dimensions)?, std::mem::size_of::<u64>())?,
        string_byte_product(4, std::mem::size_of::<String>())?,
        69,
    ])
}

fn validation_workspace_node_count(entries: usize) -> Result<usize, ModelError> {
    string_byte_sum(&[string_byte_product(2, entries)?, 1])
}

fn representation_validation_transition_workspace_bytes(
    counts: SourcePhaseRepresentationCounts,
) -> Result<usize, ModelError> {
    let nt = crate::owned_backing::checked_tree_node_bytes::<((Option<u64>, crate::StateKind), (Vec<u64>, u64))>()
        .map_err(|_| rejected())?;
    let dimensions = string_byte_sum(&[counts.operation_dimension_slots, counts.state_dimension_slots])?;
    string_byte_sum(&[
        string_byte_product(validation_workspace_node_count(counts.state_records)?, nt)?,
        string_byte_product(dimensions, std::mem::size_of::<u64>())?,
    ])
}

fn representation_validation_layer_workspace_bytes(operations: usize) -> Result<usize, ModelError> {
    let nu = crate::owned_backing::checked_tree_node_bytes::<(u64, ())>().map_err(|_| rejected())?;
    string_byte_sum(&[
        string_byte_product(
            string_byte_product(2, string_byte_product(2, operations)?.max(4))?,
            std::mem::size_of::<u64>(),
        )?,
        string_byte_product(operations.max(48), std::mem::size_of::<u64>())?,
        string_byte_product(validation_workspace_node_count(operations)?, nu)?,
    ])
}

fn representation_validation_format_workspace_bytes(digits: usize) -> Result<usize, ModelError> {
    string_byte_sum(&[string_byte_product(48, digits)?, 1754])
}

fn representation_validation_tail_workspace_bytes(
    counts: SourcePhaseRepresentationCounts,
    payload: usize,
) -> Result<usize, ModelError> {
    let nv = crate::owned_backing::checked_tree_node_bytes::<(String, Value)>().map_err(|_| rejected())?;
    let dimensions = string_byte_sum(&[counts.operation_dimension_slots, counts.state_dimension_slots])?;
    string_byte_sum(&[
        string_byte_product(string_byte_sum(&[
            string_byte_product(2, counts.attribute_entries)?, counts.attribute_objects,
        ])?, nv)?,
        payload,
        string_byte_product(dimensions, std::mem::size_of::<u64>())?,
    ])
}

fn representation_validation_workspace_bytes(
    counts: [SourcePhaseRepresentationCounts; 2],
    payload: [usize; 2],
    digits: usize,
) -> Result<usize, ModelError> {
    let nv = crate::owned_backing::checked_tree_node_bytes::<(String, Value)>().map_err(|_| rejected())?;
    let mlp_references = string_byte_product(4, std::mem::size_of::<&crate::ModelOperation>())?;
    let tail_json = string_byte_sum(&[string_byte_product(23, nv)?, 239])?;
    let phase = |index: usize| {
        string_byte_sum(&[
            representation_validation_graph_workspace_bytes(counts[index], payload[index])?,
            representation_validation_transition_workspace_bytes(counts[index])?,
            representation_validation_layer_workspace_bytes(counts[index].operations)?,
            representation_validation_format_workspace_bytes(digits)?,
            mlp_references,
            representation_validation_tail_workspace_bytes(counts[index], payload[index])?,
            tail_json,
        ])
    };
    string_byte_sum(&[payload[0], payload[1], phase(0)?, phase(1)?])
}

fn shared_dense_representation_string_bounds(
    layers: u32,
    qk_norm: bool,
    attention_bias: bool,
    epsilon: usize,
    family: &str,
    adapter: &str,
) -> Result<SourceRepresentationStringBounds, ModelError> {
    // Positive u32 layer domain: d <= 10. Longest layer operation ID <= 35,
    // state ID <= 28, external input ID <= 22, so 64 bounds each occurrence.
    // Graph output token_feedback (14 bytes) is counted separately. At most 35
    // temporary ID slots include outer hidden_input; moved Q/K norm bindings
    // are not extra simultaneously live slots. Path temporaries use max index
    // width and coexist conservatively. No loop depends on layer cardinality.
    let mut last = layers.checked_sub(1).ok_or_else(rejected)?;
    let mut digits = 1usize;
    while last >= 10 {
        last /= 10;
        digits = digits.checked_add(1).ok_or_else(rejected)?;
    }
    let layers = usize::try_from(layers).map_err(|_| rejected())?;
    let q = usize::from(qk_norm);
    let b = usize::from(attention_bias);
    let norms = 2 + 2 * q;
    let w = |suffix: &str| string_byte_sum(&["model.layers.".len(), digits, 1, suffix.len()]);
    let s = |suffix: &str| string_byte_sum(&["state.layer.".len(), digits, 1, suffix.len()]);
    let n = string_literal_bytes(&["epsilon", "weight", "weight_offset"])?;
    let j = string_literal_bytes(&["weight", "bias"])?;
    let r = string_literal_bytes(&["theta", "rotary_dimensions", "pairing", "position_policy",
        "coefficient_profile", "input_layout", "output_layout", "tail_policy"])?;
    let u = string_literal_bytes(&["state", "mode", "state_capacity", "state_layout",
        "absolute_write_positions_input", "padding_mask_input", "valid_lengths_input",
        "attention_domain", "layout", "maximum_sequence", "includes_current"])?;
    let v = string_literal_bytes(&["axis", "maximum_sequence", "semantics",
        "absolute_write_positions_input", "padding_mask_input", "valid_lengths_input"])?;
    let h = string_literal_bytes(&["weight", "tied", "input_layout", "output_layout",
        "compute_dtype", "output_dtype"])?;
    let g = string_literal_bytes(&["policy", "source"])?;
    let kl = string_byte_sum(&[string_byte_product(norms, n)?, string_byte_product(7, j)?,
        string_byte_product(4, "layout".len())?, string_byte_product(2, r)?,
        string_byte_product(2, u)?, string_byte_product(2, v)?,
        string_byte_product(2, "group_size".len())?, "head_dim".len(), "axis".len()])?;
    const D: &[&str] = &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
        "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"];
    let np = string_byte_sum(&[w("input_layernorm.weight")?, w("post_attention_layernorm.weight")?,
        string_byte_product(q, string_byte_sum(&[w("self_attn.q_norm.weight")?, w("self_attn.k_norm.weight")?])?)?])?;
    // Suffix lengths, not formatted paths. Small static folds only.
    let weights = D.iter().try_fold(0usize, |sum, stem|
        string_byte_sum(&[sum, w(stem)?, ".weight".len()]))?;
    let biases = D[..3].iter().try_fold(0usize, |sum, stem|
        string_byte_sum(&[sum, w(stem)?, ".bias".len()]))?;
    let lp = string_byte_sum(&[weights, string_byte_product(b, biases)?])?;
    let x = string_literal_bytes(&["input.positions", "input.attention_mask", "input.sequence_lengths"])?;
    let rval = string_byte_sum(&[string_literal_bytes(&["split_half", "sequential_absolute",
        "pllm.numeric.rope.q30.libm.v1", "unchanged"])?,
        string_byte_product(2, "batch_heads_sequence_feature".len())?])?;
    let vval = string_byte_sum(&["visible_valid_prefix".len(), x])?;
    let stems = D.iter().try_fold(0usize, |sum, stem| string_byte_sum(&[sum, w(stem)?]))?;
    let temporary = string_byte_sum(&[string_byte_product(35, 64)?, np, stems, weights,
        string_byte_product(b, biases)?])?;
    let counts = shared_dense_representation_counts(layers, qk_norm)?;
    let mut bounds = SourceRepresentationStringBounds {
        phase_payload_bytes: [0; 2], attribute_key_bytes: [0; 2],
        attribute_value_bytes: [0; 2], attribute_value_string_owners: [0; 2],
        identifier_string_owners: [0; 2],
        top_level_payload_bytes: string_byte_sum(&["pllm.decoder_plan.v1".len(), family.len(), adapter.len(), 64])?,
        builder_temporary_payload_bytes: temporary,
    };
    for (phase, count) in counts.iter().enumerate() {
        let p = usize::from(phase == 0);
        let kf = string_byte_sum(&["weight".len(), n, "axis".len(),
            string_byte_product(p, string_literal_bytes(&["selection", "valid_lengths_input"])?)?, h,
            string_byte_product(2, g)?])?;
        let cval = string_byte_sum(&[if p == 1 { "initialize".len() } else { "append".len() },
            string_byte_product(2, "batch_kv_heads_sequence_feature".len())?, x])?;
        let vl = string_byte_sum(&[string_byte_product(norms, epsilon)?, np, lp,
            string_byte_product(3, "batch_heads_sequence_feature".len())?, "batch_sequence_hidden".len(),
            string_byte_product(2, rval)?, s("key")?, s("value")?,
            string_byte_product(2, cval)?, string_byte_product(2, vval)?])?;
        let vf = string_byte_sum(&["model.embed_tokens.weight".len(), epsilon, "model.norm.weight".len(),
            string_byte_product(p, string_literal_bytes(&["last_valid", "input.sequence_lengths"])?)?,
            "model.embed_tokens.weight".len(), "batch_hidden".len(), "batch_vocabulary".len(),
            string_byte_product(2, "model_native".len())?,
            string_byte_product(2, string_literal_bytes(&["pllm.greedy.v1", "execution_policy"])?)?])?;
        let keys = string_byte_sum(&[string_byte_product(layers, kl)?, kf])?;
        let values = string_byte_sum(&[string_byte_product(layers, vl)?, vf])?;
        let identifiers = string_byte_sum(&[count.operations, count.input_references, count.state_records])?;
        bounds.attribute_key_bytes[phase] = keys;
        bounds.attribute_value_bytes[phase] = values;
        bounds.attribute_value_string_owners[phase] = string_byte_sum(&[
            string_byte_product(49 + 4 * q + 3 * b, layers)?, 12 + 2 * p])?;
        bounds.identifier_string_owners[phase] = string_byte_sum(&[identifiers, 1])?;
        bounds.phase_payload_bytes[phase] = string_byte_sum(&[
            string_byte_product(64, identifiers)?, 14, keys, values])?;
    }
    Ok(bounds)
}

#[cfg(test)]
thread_local! {
    static FACTORY_ATTEMPTS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn factory_attempts() -> usize {
    FACTORY_ATTEMPTS.with(|n| n.get())
}

/// Pre-construction logical metadata allowance. These are conservative, checked
/// builder bounds, not allocator observations or a process/RSS reservation.
#[derive(Debug, Clone, Copy)]
pub struct SourceMetadataEstimate {
    pub operations_per_phase: usize,
    pub states_per_phase: usize,
    pub attribute_nodes: usize,
    pub retained_string_bytes: usize,
    pub retained_metadata_bytes: usize,
    /// Header input-ID references, not references nested in attributes. None
    /// means the old metadata recipe has NO admitted request-factory proof.
    pub input_references_per_phase: Option<usize>,
    /// Combined input AND output state collections for either graph mode.
    /// `states_per_phase` above remains the old ONE-collection bound.
    pub state_records_per_phase: Option<usize>,
    /// Admitted dense IDs are <=64 bytes: layer.{usize}.{suffix} <=45,
    /// state.layer.{usize}.{key/value} <=38, fixed public inputs <=22. Attributes
    /// and source paths retain their SEPARATE aggregate string accounting.
    /// Zero on an unadmitted recipe is NOT a usable request contract.
    pub max_identifier_bytes: usize,
}

macro_rules! define_preflight_metadata {
    ($name:ident, $error:ident, $reject:ident, $recipe:ident, $positive:ident,
        $field:ident, $operations:ident) => {
    /// Additional opt-in admission; old lowering entrypoints/digests are unchanged.
    /// Callers still bound config bytes, and must bound serialized output before
    /// materializing a canonical document. Mapping formulas precede expansion.
    pub fn $name(
        &self,
        document: &Value,
        workload: DecoderWorkload,
        max_operations: usize,
        max_string: usize,
        max_nodes: usize,
        max_strings: usize,
    ) -> Result<SourceMetadataEstimate, $error> {
        fn strings(
            v: &Value,
            depth: usize,
            ceiling: usize,
            nodes: &mut usize,
        ) -> Result<(), $error> {
            *nodes = nodes.checked_add(1).ok_or_else($reject)?;
            if depth > 16 || *nodes > 32768 {
                return Err($reject());
            }
            match v {
                Value::String(s) if s.len() > ceiling => return Err($reject()),
                Value::Array(a) => {
                    for v in a {
                        strings(v, depth + 1, ceiling, nodes)?;
                    }
                }
                Value::Object(m) => {
                    for (k, v) in m {
                        if k.len() > ceiling {
                            return Err($reject());
                        }
                        strings(v, depth + 1, ceiling, nodes)?;
                    }
                }
                _ => {}
            }
            Ok(())
        }
        // In particular, reject a huge valid decimal before each norm clones it.
        let mut config_nodes = 0;
        strings(document, 0, max_string, &mut config_nodes)?;
        let recipe = super::source_mappings::$recipe(document)?;
        let layers = $positive($field(document, recipe.layer_key)?, self.max_layers)?;
        if workload.batch == 0 || workload.max_input_tokens == 0 || workload.max_new_tokens == 0 {
            return Err($reject());
        }
        let operations = $operations(layers, recipe.operations_per_layer, recipe.fixed_operations)?;
        if operations > max_operations {
            return Err($reject());
        }
        let layers = usize::try_from(layers).map_err(|_| $reject())?;
        let nodes = layers
            .checked_mul(recipe.attribute_nodes_per_layer as usize)
            .and_then(|n| n.checked_add(256))
            .and_then(|n| n.checked_mul(2))
            .and_then(|n| n.checked_add(config_nodes * 2))
            .ok_or_else($reject)?;
        let epsilon = document
            .get("rms_norm_eps")
            .or_else(|| document.get("layer_norm_epsilon"))
            .and_then(Value::as_str)
            .map_or(32, str::len);
        // Static paths/IDs/keys are bounded by the registered builder recipes;
        // 4 KiB/layer/view covers their aggregate string payload. Norms may clone
        // epsilon four times/layer/view (Q/K norms), plus the final norm.
        let retained_strings = layers
            .checked_mul(4096)
            .and_then(|n| n.checked_add(4096))
            .and_then(|n| {
                (layers * 4 + 1)
                    .checked_mul(epsilon)
                    .and_then(|e| n.checked_add(e))
            })
            .and_then(|n| n.checked_mul(2))
            .ok_or_else($reject)?;
        if nodes > max_nodes || retained_strings > max_strings {
            return Err($reject());
        }
        // Registered recipes bound ordinary op attributes at 8 KiB of map/vector
        // backing (four sparse BTree nodes plus arrays/nested fields). A further
        // 256 KiB/view covers the once-per-view source config. A standard BTree
        // node has 11 key/value slots and 12 edges (<1024 B on this ABI). Leaf
        // headers, op vectors and strings are additional below. The importer
        // separately prices phase overlap, not process allocator/RSS usage.
        let retained = nodes
            .checked_mul(std::mem::size_of::<Value>())
            .and_then(|n| {
                operations
                    .checked_mul(2)
                    .and_then(|o| {
                        o.checked_mul(std::mem::size_of::<crate::ModelOperation>() + 512 + 8192)
                    })
                    .and_then(|o| n.checked_add(o))
            })
            .and_then(|n| n.checked_add(2 * (256 << 10)))
            .and_then(|n| {
                retained_strings
                    .checked_mul(2)
                    .and_then(|s| n.checked_add(s))
            })
            .ok_or_else($reject)?;
        // Three new checked operations, two optional-proof branches. These
        // remain in the actual paid factory quote; no graph/ID rescan occurs.
        let input_references_per_phase = match recipe.max_operation_inputs {
            Some(n) => Some(operations.checked_mul(n).ok_or_else($reject)?),
            None => None,
        };
        let state_records_per_phase = match recipe.state_collections_per_graph {
            Some(n) => Some(layers.checked_mul(2).and_then(|s| s.checked_mul(n)).ok_or_else($reject)?),
            None => None,
        };
        Ok(SourceMetadataEstimate {
            operations_per_phase: operations,
            states_per_phase: layers * 2,
            attribute_nodes: nodes,
            retained_string_bytes: retained_strings,
            retained_metadata_bytes: retained,
            input_references_per_phase,
            state_records_per_phase,
            max_identifier_bytes: recipe.max_identifier_bytes.unwrap_or(0),
        })
    }
    };
}

impl DecoderExpansionBudget {
    define_preflight_metadata!(preflight_metadata, ModelError, rejected, metadata_expansion,
        positive, field, checked_phase_operations);
    define_preflight_metadata!(preflight_metadata_bounded, SourceQuoteRefusal, rejected_fixed,
        metadata_expansion_bounded, positive_bounded, field_bounded, checked_phase_operations_bounded);
}

/// Logical expansion limits, not a process-memory or source-byte allowance.
/// Callers must bound configuration bytes before parsing. Unsupported source
/// mappings reject rather than constructing a graph without this admission.
#[derive(Clone, Copy, Debug)]
pub struct DecoderExpansionBudget {
    pub max_layers: u64,
    pub max_feature_width: u64,
    pub max_attention_heads: u64,
    pub max_vocabulary: u64,
    /// Maximum semantic activation/state elements; source parameter shapes are
    /// bounded by the separate width/vocabulary ceilings, not this field.
    pub max_tensor_elements: u64,
}

#[derive(Clone, Copy)]
pub(super) enum HeadWidth {
    HiddenPerHead,
    SourceField,
}

macro_rules! define_checked_phase_operations {
    ($name:ident, $error:ident, $reject:ident) => {
fn $name(layers: u64, per_layer: u64, fixed: u64) -> Result<usize, $error> {
    scalar_phase_operations(layers, per_layer, fixed).map_err(|_| $reject())
}
    };
}
define_checked_phase_operations!(checked_phase_operations, ModelError, rejected);
define_checked_phase_operations!(checked_phase_operations_bounded, SourceQuoteRefusal, rejected_fixed);
fn scalar_phase_operations(
    layers: u64,
    per_layer: u64,
    fixed: u64,
) -> Result<usize, SourceScalarSummaryError> {
    usize::try_from(
        layers
            .checked_mul(per_layer)
            .and_then(|n| n.checked_add(fixed))
            .ok_or(SourceScalarSummaryError::Overflow)?,
    )
    .map_err(|_| SourceScalarSummaryError::Overflow)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceScalarSummaryError {
    Unsupported,
    Invalid,
    Overflow,
}

/// Bounded logical scalar-query visits, not CPU fuel/opaque std internals.
/// Prepay before querying; this performs no source/model/native factory.
pub const SOURCE_SCALAR_SUMMARY_WORK: u64 = 4096;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SourceScalarSummary {
    pub layers: u64,
    pub hidden: u64,
    pub intermediate: u64,
    pub attention_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub query_width: u64,
    pub kv_width: u64,
    pub vocabulary: u64,
    pub shape_elements: [u64; 7],
    pub operations_per_phase: usize,
}
impl SourceScalarSummary {
    pub fn feature_width(&self) -> u64 {
        self.hidden
            .max(self.intermediate)
            .max(self.query_width)
            .max(self.kv_width)
    }
    pub fn semantic_elements(&self) -> u64 {
        self.shape_elements.iter().copied().max().unwrap_or(0)
    }
}

/// Exact scalar geometry using the registered preflight's head-width/default
/// contract; no family dispatch here and no parsing, allocation or construction.
pub fn source_scalar_summary(
    document: &Value,
    workload: DecoderWorkload,
) -> Result<SourceScalarSummary, SourceScalarSummaryError> {
    let mut summary = super::source_mappings::dense_scalar_summary(document, workload)?;
    let recipe = super::source_mappings::metadata_expansion_entry(document)
        .ok_or(SourceScalarSummaryError::Unsupported)?;
    summary.operations_per_phase =
        scalar_phase_operations(scalar_field(document, recipe.layer_key)?,
            recipe.operations_per_layer, recipe.fixed_operations)?;
    Ok(summary)
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SelectionFailure {
    NoAdmittedFactory,
    NoExpansionContract,
    InvalidExpansion,
}

/// Fixed diagnostic transport for the inactive bounded quotation leaf.
/// No owned message, source rerun, or admission/payment authority.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceQuoteRefusal {
    NoAdmittedFactory,
    NoExpansionContract,
    InvalidExpansion,
    NoMetadataExpansionContract,
}

impl std::fmt::Display for SourceQuoteRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NoAdmittedFactory => "source has no admitted Value factory",
            Self::NoExpansionContract => "source has no bounded expansion contract",
            Self::InvalidExpansion => "decoder source expansion budget exceeded or invalid",
            Self::NoMetadataExpansionContract => "source has no bounded metadata expansion contract",
        })
    }
}
impl std::error::Error for SourceQuoteRefusal {}

impl SelectionFailure {
    pub(super) fn into_bounded_refusal(self) -> SourceQuoteRefusal {
        match self {
            Self::NoAdmittedFactory => SourceQuoteRefusal::NoAdmittedFactory,
            Self::NoExpansionContract => SourceQuoteRefusal::NoExpansionContract,
            Self::InvalidExpansion => SourceQuoteRefusal::InvalidExpansion,
        }
    }

    pub(super) fn into_model_error(self) -> ModelError {
        match self {
            Self::NoAdmittedFactory => {
                ModelError::Unsupported("source has no admitted Value factory".into())
            }
            Self::NoExpansionContract => {
                ModelError::Unsupported("source has no bounded expansion contract".into())
            }
            Self::InvalidExpansion => ModelError::InvalidConfig(
                "decoder source expansion budget exceeded or invalid".into(),
            ),
        }
    }
}

macro_rules! define_rejected {
    ($name:ident, $error:ident, $convert:ident) => {
fn $name() -> $error {
    SelectionFailure::InvalidExpansion.$convert()
}
    };
}
define_rejected!(rejected, ModelError, into_model_error);
define_rejected!(rejected_fixed, SourceQuoteRefusal, into_bounded_refusal);

macro_rules! define_positive {
    ($name:ident, $error:ident, $convert:ident) => {
fn $name(value: u64, ceiling: u64) -> Result<u64, $error> {
    positive_fixed(value, ceiling).map_err(SelectionFailure::$convert)
}
    };
}
define_positive!(positive, ModelError, into_model_error);
define_positive!(positive_bounded, SourceQuoteRefusal, into_bounded_refusal);

fn positive_fixed(value: u64, ceiling: u64) -> Result<u64, SelectionFailure> {
    if value == 0 || value > ceiling {
        return Err(SelectionFailure::InvalidExpansion);
    }
    Ok(value)
}

fn nonzero(value: u64) -> Result<u64, SourceScalarSummaryError> {
    if value == 0 {
        Err(SourceScalarSummaryError::Invalid)
    } else {
        Ok(value)
    }
}

macro_rules! define_field {
    ($name:ident, $error:ident, $reject:ident) => {
fn $name(document: &Value, key: &str) -> Result<u64, $error> {
    scalar_field(document, key).map_err(|_| $reject())
}
    };
}
define_field!(field, ModelError, rejected);
define_field!(field_bounded, SourceQuoteRefusal, rejected_fixed);
fn scalar_field(document: &Value, key: &str) -> Result<u64, SourceScalarSummaryError> {
    document
        .get(key)
        .and_then(Value::as_u64)
        .ok_or(SourceScalarSummaryError::Invalid)
}

fn optional_field(
    document: &Value,
    key: &str,
    fallback: u64,
) -> Result<u64, SourceScalarSummaryError> {
    match document.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(value) => value.as_u64().ok_or(SourceScalarSummaryError::Invalid),
    }
}

fn checked_product(values: &[u64]) -> Result<u64, SourceScalarSummaryError> {
    let value = values
        .iter()
        .try_fold(1u64, |total, value| total.checked_mul(*value))
        .ok_or(SourceScalarSummaryError::Overflow)?;
    nonzero(value)
}

/// Dimension layout shared by the registered ordinary dense source readers.
/// Their existing validators still check architectural and numeric semantics.
pub(super) fn preflight_dense_source(
    document: &Value,
    workload: DecoderWorkload,
    budget: DecoderExpansionBudget,
    head_width: HeadWidth,
) -> Result<(), ModelError> {
    // Legacy/nonregistered adapters retain the original conservative envelope.
    preflight_dense_readout_source(
        document,
        workload,
        budget,
        head_width,
        ReadoutContract::FullPrefix,
    )
}

/// Registered mapping evidence, not an execution mode or caller permission.
#[derive(Clone, Copy)]
pub(super) enum ReadoutContract {
    FullPrefix,
    LastToken,
}

macro_rules! define_dense_readout_adapter {
    ($name:ident, $error:ident, $convert:ident) => {
pub(super) fn $name(
    document: &Value,
    workload: DecoderWorkload,
    budget: DecoderExpansionBudget,
    head_width: HeadWidth,
    readout: ReadoutContract,
) -> Result<(), $error> {
    preflight_dense_readout_fixed(document, workload, budget, head_width, readout)
        .map_err(SelectionFailure::$convert)
}
    };
}
define_dense_readout_adapter!(preflight_dense_readout_source, ModelError, into_model_error);
define_dense_readout_adapter!(preflight_dense_readout_bounded, SourceQuoteRefusal, into_bounded_refusal);

pub(super) fn preflight_dense_readout_fixed(
    document: &Value,
    workload: DecoderWorkload,
    budget: DecoderExpansionBudget,
    head_width: HeadWidth,
    readout: ReadoutContract,
) -> Result<(), SelectionFailure> {
    let summary = dense_scalar_summary(document, workload, head_width, readout)
        .map_err(|_| SelectionFailure::InvalidExpansion)?;
    positive_fixed(summary.layers, budget.max_layers)?;
    positive_fixed(summary.hidden, budget.max_feature_width)?;
    positive_fixed(summary.intermediate, budget.max_feature_width)?;
    positive_fixed(summary.attention_heads, budget.max_attention_heads)?;
    positive_fixed(summary.kv_heads, budget.max_attention_heads)?;
    positive_fixed(summary.head_dim, budget.max_feature_width)?;
    positive_fixed(summary.vocabulary, budget.max_vocabulary)?;
    positive_fixed(summary.query_width, budget.max_feature_width)?;
    positive_fixed(summary.kv_width, budget.max_feature_width)?;
    for elements in summary.shape_elements {
        positive_fixed(elements, budget.max_tensor_elements)?;
    }
    Ok(())
}

pub(super) fn dense_scalar_summary(
    document: &Value,
    workload: DecoderWorkload,
    head_width: HeadWidth,
    readout: ReadoutContract,
) -> Result<SourceScalarSummary, SourceScalarSummaryError> {
    let layers = nonzero(scalar_field(document, "num_hidden_layers")?)?;
    let hidden = nonzero(scalar_field(document, "hidden_size")?)?;
    let intermediate = nonzero(scalar_field(document, "intermediate_size")?)?;
    let heads = nonzero(scalar_field(document, "num_attention_heads")?)?;
    let kv_heads = nonzero(optional_field(document, "num_key_value_heads", heads)?)?;
    let head_dim = nonzero(match head_width {
        HeadWidth::HiddenPerHead => hidden / heads,
        HeadWidth::SourceField => scalar_field(document, "head_dim")?,
    })?;
    let vocabulary = nonzero(scalar_field(document, "vocab_size")?)?;
    let query_width = checked_product(&[heads, head_dim])?;
    let kv_width = checked_product(&[kv_heads, head_dim])?;
    if workload.batch == 0 || workload.max_input_tokens == 0 || workload.max_new_tokens == 0 {
        return Err(SourceScalarSummaryError::Invalid);
    }
    let capacity = workload
        .max_input_tokens
        .checked_add(workload.max_new_tokens)
        .and_then(|total| total.checked_sub(1))
        .ok_or(SourceScalarSummaryError::Overflow)?;
    let batch = workload.batch;
    let rows = workload.max_input_tokens;
    let readout_rows = match readout {
        ReadoutContract::FullPrefix => rows,
        ReadoutContract::LastToken => 1,
    };
    // Preflight is also used before an owned constructor has reserved its
    // payload. Shape inspection must not allocate temporary Vecs at that seam.
    let shapes = [
        &[batch, rows, hidden][..],
        &[batch, rows, intermediate][..],
        &[batch, readout_rows, vocabulary][..],
        &[batch, rows, heads, head_dim][..],
        &[batch, heads, rows, rows][..],
        &[batch, heads, capacity][..],
        &[batch, kv_heads, capacity, head_dim][..],
    ];
    let mut shape_elements = [0; 7];
    for (result, shape) in shape_elements.iter_mut().zip(shapes) {
        *result = checked_product(shape)?;
    }
    Ok(SourceScalarSummary {
        layers,
        hidden,
        intermediate,
        attention_heads: heads,
        kv_heads,
        head_dim,
        query_width,
        kv_width,
        vocabulary,
        shape_elements,
        operations_per_phase: 0,
    })
}

// Const-only lexical capacity algebra. None of these functions is called by a
// quotation algorithm. Each row carries BOTH additive bytes and nominal maxima.
pub(crate) mod quote_layout {
    use std::{convert::Infallible, mem::size_of, ops::ControlFlow};

    #[derive(Clone, Copy)]
    pub(crate) struct Profile { pub(crate) bytes: usize, pub(crate) max: usize }
    pub(crate) const fn add(a: usize, b: usize) -> usize {
        match a.checked_add(b) { Some(n) => n, None => panic!("models quote control layout overflow") }
    }
    pub(crate) const fn mul(a: usize, b: usize) -> usize {
        match a.checked_mul(b) { Some(n) => n, None => panic!("models quote control layout overflow") }
    }
    pub(crate) const fn maximum(a: usize, b: usize) -> usize { if a > b { a } else { b } }
    impl Profile {
        pub(crate) const fn times(self, n: usize) -> Self {
            Self { bytes: mul(self.bytes, n), max: self.max }
        }
    }
    pub(crate) const fn union<const N: usize>(rows: [Profile; N]) -> Profile {
        let mut result = Profile { bytes: 0, max: 0 };
        let mut i = 0;
        while i < N {
            result.bytes = add(result.bytes, rows[i].bytes);
            result.max = maximum(result.max, rows[i].max);
            i += 1;
        }
        result
    }
    pub(crate) const fn a<T>() -> Profile { Profile { bytes: mul(2, size_of::<T>()), max: size_of::<T>() } }
    pub(crate) const fn v<T>() -> Profile { Profile { bytes: mul(4, size_of::<T>()), max: size_of::<T>() } }
    pub(crate) const fn e<T, X>() -> Profile {
        union([v::<T>(), v::<Option<T>>(), v::<Result<T, X>>(),
            v::<ControlFlow<Result<Infallible, X>, T>>(), v::<Result<Infallible, X>>()])
    }
    pub(crate) const fn b<A, T>() -> Profile { union([a::<A>(), v::<T>()]) }
    pub(crate) const fn c<A, T, X>() -> Profile { union([a::<A>(), e::<T, X>()]) }
    pub(crate) const fn map<X, T, Y>() -> Profile { union([a::<(X,)>(), e::<T, Y>()]) }
    pub(crate) const fn closure<Capture, Args, T>() -> Profile {
        union([v::<Capture>(), a::<Args>(), v::<T>()])
    }
    pub(crate) const fn result_closure<Capture, Args, T, X>() -> Profile {
        union([v::<Capture>(), a::<Args>(), e::<T, X>()])
    }
    pub(crate) const fn ot<T>() -> Profile {
        union([v::<ControlFlow<Option<Infallible>, T>>(), v::<Option<Infallible>>()])
    }

    /// Additive typed alignment metadata; existing inventories retain Profile.
    #[derive(Clone, Copy)]
    pub(crate) struct AlignedProfile {
        pub(crate) profile: Profile,
        pub(crate) max_align: usize,
    }
    impl AlignedProfile {
        pub(crate) const fn slot<T>() -> Self {
            Self { profile: Profile { bytes: size_of::<T>(), max: size_of::<T>() },
                max_align: std::mem::align_of::<T>() }
        }
        pub(crate) const fn times(self, n: usize) -> Self {
            Self { profile: self.profile.times(n), max_align: self.max_align }
        }
    }
    pub(crate) const fn aligned_union<const N: usize>(rows: [AlignedProfile; N]) -> AlignedProfile {
        let mut result = AlignedProfile { profile: Profile { bytes: 0, max: 0 }, max_align: 1 };
        let mut i = 0;
        while i < N {
            result.profile = union([result.profile, rows[i].profile]);
            result.max_align = maximum(result.max_align, rows[i].max_align);
            i += 1;
        }
        result
    }

    #[cfg(test)]
    mod aligned_tests {
        use super::*;
        use std::mem::align_of;

        #[repr(align(64))]
        struct AlignedZst;

        #[test]
        fn typed_alignment_preserves_nominal_profile_and_empty_repetition() {
            const EMPTY: AlignedProfile = aligned_union([]);
            const ZST: AlignedProfile = AlignedProfile::slot::<AlignedZst>();
            const TUPLE: AlignedProfile = AlignedProfile::slot::<(u8, u64)>();
            const JOINED: AlignedProfile = aligned_union([ZST, TUPLE.times(3)]);
            assert_eq!((EMPTY.profile.bytes, EMPTY.profile.max, EMPTY.max_align), (0, 0, 1));
            assert_eq!((ZST.profile.bytes, ZST.profile.max, ZST.max_align), (0, 0, 64));
            assert_eq!(JOINED.profile.bytes, 3 * size_of::<(u8, u64)>());
            assert_eq!(JOINED.profile.max, size_of::<(u8, u64)>());
            assert_eq!(JOINED.max_align, 64.max(align_of::<(u8, u64)>()));
            let legacy = union([
                Profile { bytes: size_of::<AlignedZst>(), max: size_of::<AlignedZst>() },
                Profile { bytes: size_of::<(u8, u64)>(), max: size_of::<(u8, u64)>() }.times(3),
            ]);
            assert_eq!((JOINED.profile.bytes, JOINED.profile.max), (legacy.bytes, legacy.max));
            let zero = JOINED.times(0);
            assert_eq!((zero.profile.bytes, zero.profile.max, zero.max_align),
                (0, JOINED.profile.max, JOINED.max_align));
            let repeated_empty = EMPTY.times(7);
            assert_eq!((repeated_empty.profile.bytes, repeated_empty.profile.max, repeated_empty.max_align), (0, 0, 1));
        }

        #[test]
        #[should_panic(expected = "models quote control layout overflow")]
        fn aligned_union_retains_checked_byte_addition() {
            let huge = AlignedProfile { profile: Profile { bytes: usize::MAX, max: 1 }, max_align: 1 };
            let _ = aligned_union([huge, AlignedProfile::slot::<u8>()]);
        }

        #[test]
        #[should_panic(expected = "models quote control layout overflow")]
        fn aligned_repetition_retains_checked_byte_multiplication() {
            let _ = AlignedProfile::slot::<u16>().times(usize::MAX);
        }
    }
}

mod bounded_quote_profile {
    use super::{quote_layout::*, *};
    use std::{array::IntoIter, iter::{Copied, Zip}, num::TryFromIntError, ops::RangeFull, slice::{Iter, IterMut}};
    type J = &'static Value;
    type S = &'static str;
    type U = &'static usize;
    type R = SourceQuoteRefusal;
    type F = SelectionFailure;
    type X = SourceScalarSummaryError;
    type SS = SourceScalarSummary;
    type SM = SourceMetadataEstimate;
    type BI = crate::owned_backing::Error;
    type Recipe = super::super::source_mappings::MetadataRecipe;
    type Representation = (super::super::source_mappings::RepresentationRecipe, HeadWidth, ReadoutContract);
    type Lower = fn(&Value, DecoderWorkload) -> Result<DecoderPlan, ModelError>;
    type Selected = (Lower, Option<Representation>, Option<crate::config_census::CensusCallback>);
    type Shapes = [&'static [u64]; 7];
    type ShapeInto = IntoIter<&'static [u64], 7>;
    type ShapeResults = IterMut<'static, u64>;
    type ShapeZip = Zip<ShapeResults, ShapeInto>;
    type ShapeItem = (&'static mut u64, &'static [u64]);
    type ArrayIter = Iter<'static, Value>;
    type ObjectIter = serde_json::map::Iter<'static>;
    type ObjectItem = (&'static String, J);
    type StringArgs = (J, usize, usize, &'static mut usize);

    // new: original twelve checked operations; two backing maps; eight fixed
    // rejection invocations. Calls do not recursively duplicate callee bodies.
    const NEW: Profile = union([
        c::<(J, DecoderWorkload, DecoderExpansionBudget), Selected, R>(),
        c::<(&'static DecoderExpansionBudget, J, DecoderWorkload, usize, usize, usize, usize), SM, R>(),
        c::<(J, usize), usize, BI>(), c::<(), usize, BI>(), map::<BI, usize, R>().times(2),
        b::<(), R>().times(8), b::<(usize, usize), Option<usize>>().times(12), e::<usize, R>().times(5),
        b::<(Option<usize>,), Option<usize>>().times(7),
        closure::<(U,), (usize,), Option<usize>>().times(5),
        closure::<(), (usize,), Option<usize>>().times(2),
        b::<(usize, usize), bool>(), v::<Lower>(), v::<Option<Representation>>(),
        v::<Option<crate::config_census::CensusCallback>>(), v::<SM>(), v::<usize>().times(7),
    ]);

    const STRINGS: Profile = union([
        b::<(usize, usize), Option<usize>>(), e::<usize, R>(), b::<(), R>().times(4),
        b::<(usize, usize), bool>().times(4), b::<(bool, bool), bool>(),
        b::<(&'static String,), usize>().times(2), v::<&'static String>(),
        v::<&'static Vec<Value>>(), v::<&'static serde_json::Map<String, Value>>(),
        b::<(&'static Vec<Value>,), ArrayIter>(), b::<(&'static serde_json::Map<String, Value>,), ObjectIter>(),
        v::<ArrayIter>(), v::<ObjectIter>(),
        b::<(&'static mut ArrayIter,), Option<J>>(), b::<(&'static mut ObjectIter,), Option<ObjectItem>>(),
        v::<J>(), v::<ObjectItem>(), b::<(usize, usize), usize>().times(2),
        c::<StringArgs, (), R>().times(2),
    ]);

    const METADATA: Profile = union([
        c::<StringArgs, (), R>(), b::<(), R>().times(9),
        c::<(J,), Recipe, R>(), c::<(J, S), u64, R>(), c::<(u64, u64), u64, R>(),
        c::<(u64, u64, u64), usize, R>(), c::<(u64,), usize, TryFromIntError>(),
        map::<TryFromIntError, usize, R>(),
        b::<(u64, u64), bool>().times(3), b::<(bool, bool), bool>().times(3),
        b::<(usize, usize), bool>().times(3),
        b::<(usize, usize), Option<usize>>().times(19), e::<usize, R>().times(5),
        b::<(Option<usize>,), Option<usize>>().times(14),
        closure::<(), (usize,), Option<usize>>().times(6),
        closure::<(U,), (usize,), Option<usize>>().times(7),
        closure::<(U, U), (usize,), Option<usize>>(),
        b::<(usize, usize), usize>().times(4), // config_nodes*2, layers*4+1, layers*2
        b::<(u64,), usize>(), // recipe.attribute_nodes_per_layer as usize
        b::<(J, S), Option<J>>().times(2),
        b::<(Option<J>,), Option<J>>(), closure::<(&'static J,), (), Option<J>>(),
        b::<(Option<J>,), Option<S>>(), b::<(J,), Option<S>>(),
        b::<(Option<S>, usize), usize>(), b::<(S,), usize>(),
        b::<(Option<usize>, usize), usize>(),
        v::<usize>().times(9), v::<u64>(), v::<Recipe>(),
        v::<Option<usize>>().times(6), // two residents, two Some and two None
    ]);

    // Fixed three-arm conversion, rejected's two-level chain, and the dense
    // adapter remain actual B/C/map families. No String family is substituted.
    const HELPERS: Profile = union([
        v::<F>(), b::<(F,), R>(), // rejected_fixed -> into_bounded_refusal
        c::<(u64, u64), u64, F>(), map::<F, u64, R>(), v::<R>(), // positive_bounded
        c::<(J, S), u64, X>(), map::<X, u64, R>(), b::<(), R>(), // field_bounded
        c::<(u64, u64, u64), usize, X>(), map::<X, usize, R>(), b::<(), R>(),
        c::<(J, DecoderWorkload, DecoderExpansionBudget, HeadWidth, ReadoutContract), (), F>(),
        map::<F, (), R>(), v::<R>(),
        // scalar_phase_operations: two checked operations and native conversion.
        b::<(u64, u64), Option<u64>>().times(2), e::<u64, X>(),
        b::<(Option<u64>,), Option<u64>>(), closure::<(&'static u64,), (u64,), Option<u64>>(),
        c::<(u64,), usize, TryFromIntError>(), map::<TryFromIntError, usize, X>(),
        v::<X>().times(5), // phase's error/mapper, field/optional/product producers
        // positive_fixed / nonzero; their direct Err returns use incoming E.
        b::<(u64, u64), bool>().times(3), b::<(bool, bool), bool>(),
        // scalar_field and optional_field are separate bodies.
        b::<(J, S), Option<J>>().times(2), b::<(Option<J>,), Option<u64>>(),
        b::<(J,), Option<u64>>().times(2), e::<u64, X>().times(2), v::<J>(),
        // checked_product: Option fold, its Option-Try/residual, then nonzero.
        b::<(&'static [u64],), Iter<'static, u64>>(), v::<Iter<'static, u64>>(),
        b::<(&'static mut Iter<'static, u64>, u64), Option<u64>>(), v::<Option<&'static u64>>(),
        closure::<(), (u64, &'static u64), Option<u64>>(),
        b::<(u64, u64), Option<u64>>(), ot::<u64>(), e::<u64, X>(), v::<u64>(), c::<(u64,), u64, X>(),
    ]);

    const SCALAR: Profile = union([
        // source_scalar_summary body, not the compiler-owned external edge.
        c::<(J, DecoderWorkload), SS, X>(), b::<(J,), Option<Recipe>>(), e::<Recipe, X>(),
        c::<(J, S), u64, X>(), c::<(u64, u64, u64), usize, X>(), v::<SS>(), v::<Recipe>(),
        v::<X>().times(2), // metadata absence and dense-capacity overflow producers
        // summary accessors, no new summary-array owner for semantic_elements.
        b::<(u64, u64), u64>().times(3),
        b::<(&'static [u64],), Iter<'static, u64>>(),
        b::<(Iter<'static, u64>,), Copied<Iter<'static, u64>>>(),
        b::<(Copied<Iter<'static, u64>>,), Option<u64>>(), b::<(Option<u64>, u64), u64>(),
        // Fixed dense preflight body: nine scalar ceilings and one loop site.
        c::<(J, DecoderWorkload, HeadWidth, ReadoutContract), SS, X>(), map::<X, SS, F>(),
        v::<F>(), v::<SS>(), c::<(u64, u64), u64, F>().times(10),
        v::<[u64; 7]>(), b::<([u64; 7],), IntoIter<u64, 7>>(), v::<IntoIter<u64, 7>>(),
        b::<(&'static mut IntoIter<u64, 7>,), Option<u64>>(), v::<u64>(),
        // Dense scalar body: six fields, one optional field, seven nonzero,
        // three product sites (the shape loop reuses its one site).
        c::<(J, S), u64, X>().times(6), c::<(J, S, u64), u64, X>(),
        c::<(u64,), u64, X>().times(7), c::<(&'static [u64],), u64, X>().times(3),
        b::<(u64, u64), u64>(), b::<(u64, u64), bool>().times(3),
        b::<(bool, bool), bool>().times(2),
        b::<(u64, u64), Option<u64>>().times(2), e::<u64, X>(),
        b::<(Option<u64>,), Option<u64>>(), closure::<(), (u64,), Option<u64>>(),
        v::<u64>().times(13),
        // Actual array/iterator owners, not a maximum-array surrogate.
        v::<[u64; 2]>().times(2), v::<[u64; 3]>().times(4), v::<[u64; 4]>().times(3),
        v::<[u64; 7]>(), v::<Shapes>(), v::<&'static [u64; 2]>().times(2),
        b::<(&'static [u64; 3], RangeFull), &'static [u64]>().times(4),
        b::<(&'static [u64; 4], RangeFull), &'static [u64]>().times(3),
        v::<&'static mut [u64; 7]>(), v::<&'static [u64; 7]>(),
        b::<(&'static mut [u64],), ShapeResults>(), b::<(Shapes,), ShapeInto>(),
        b::<(ShapeResults, Shapes), ShapeZip>(), v::<ShapeZip>(),
        b::<(&'static mut ShapeZip,), Option<ShapeItem>>(), v::<ShapeItem>(),
    ]);
    // The constructor's incoming return family is charged at its source_work
    // callsite. Keep its nominal layouts in this owner's domain without adding
    // another E family or a fictitious resident Q to the additive inventory.
    const CONSTRUCTOR_NOMINAL: Profile = Profile {
        bytes: 0,
        max: e::<ConfigLowererQuote<'static>, SourceQuoteRefusal>().max,
    };
    pub(super) const PROFILE: Profile = union([
        NEW, METADATA, HELPERS, SCALAR, STRINGS.times(18), CONSTRUCTOR_NOMINAL,
    ]);

    #[cfg(test)]
    mod regression {
        use super::*;
        use std::{convert::Infallible, mem::size_of, ops::ControlFlow};
        fn aa<T>() -> usize { 2 * size_of::<T>() }
        fn vv<T>() -> usize { 4 * size_of::<T>() }
        fn ee<T, X>() -> usize {
            4 * (size_of::<T>() + size_of::<Option<T>>() + size_of::<Result<T, X>>()
                + size_of::<ControlFlow<Result<Infallible, X>, T>>() + size_of::<Result<Infallible, X>>())
        }
        #[test]
        fn bounded_string_frame_is_independent_site_sum_not_a_layout_maximum() {
            // Section 7: increment; four refusal sites; four comparisons/one
            // OR; two len calls; both iterator arms; both recursive edges.
            let expected = aa::<(usize, usize)>() + vv::<Option<usize>>() + ee::<usize, R>()
                + 4 * (aa::<()>() + vv::<R>())
                + 4 * (aa::<(usize, usize)>() + vv::<bool>()) + aa::<(bool, bool)>() + vv::<bool>()
                + 2 * (aa::<(&String,)>() + vv::<usize>()) + vv::<&String>()
                + vv::<&Vec<Value>>() + vv::<&serde_json::Map<String, Value>>()
                + aa::<(&Vec<Value>,)>() + vv::<ArrayIter>()
                + aa::<(&serde_json::Map<String, Value>,)>() + vv::<ObjectIter>()
                + vv::<ArrayIter>() + vv::<ObjectIter>()
                + aa::<(&mut ArrayIter,)>() + vv::<Option<J>>()
                + aa::<(&mut ObjectIter,)>() + vv::<Option<ObjectItem>>()
                + vv::<J>() + vv::<ObjectItem>()
                + 2 * (aa::<(usize, usize)>() + vv::<usize>())
                + 2 * (aa::<StringArgs>() + ee::<(), R>());
            assert_eq!(STRINGS.bytes, expected);
            assert_eq!(PROFILE.bytes, NEW.bytes + METADATA.bytes + HELPERS.bytes + SCALAR.bytes + 18 * expected);
            assert!(PROFILE.max >= size_of::<SourceScalarSummary>());
            assert!(PROFILE.max >= size_of::<ConfigLowererQuote<'static>>());
            assert!(PROFILE.max >= size_of::<ShapeZip>());
            assert!(PROFILE.max >= size_of::<Result<Infallible, R>>());
        }
        #[test]
        fn bounded_direct_quote_recursion_includes_the_depth_17_rejection_frame() {
            let workload = DecoderWorkload { batch: 1, max_input_tokens: 1, max_new_tokens: 1 };
            let expansion = DecoderExpansionBudget { max_layers: 1, max_feature_width: 8,
                max_attention_heads: 2, max_vocabulary: 8, max_tensor_elements: 64 };
            let limits = ConfigLowererLimits { max_operations_per_phase: 4096, max_string_bytes: 1024,
                max_attribute_nodes: 1 << 20, max_retained_strings: 1 << 20, max_factory_bytes: 1 << 30 };
            for (wrappers, accepted) in [(15, true), (16, false)] {
                let mut source = serde_json::json!({"model_type":"qwen2","num_hidden_layers":1,
                    "hidden_size":4,"intermediate_size":8,"num_attention_heads":2,
                    "num_key_value_heads":1,"head_dim":2,"vocab_size":8});
                let mut nested = Value::Null;
                for _ in 0..wrappers { nested = Value::Array(vec![nested]); }
                source["extra"] = nested;
                let bounded = ConfigLowererQuote::new_bounded(&source, workload, expansion, limits);
                let legacy = ConfigLowererQuote::new(&source, workload, expansion, limits);
                assert_eq!(bounded.is_ok(), accepted);
                assert_eq!(legacy.is_ok(), accepted);
                if !accepted {
                    assert_eq!(bounded.err(), Some(SourceQuoteRefusal::InvalidExpansion));
                    match legacy.err().unwrap() {
                        ModelError::InvalidConfig(message) => assert_eq!(message,
                            "decoder source expansion budget exceeded or invalid"),
                        other => panic!("unexpected legacy depth error: {other:?}"),
                    }
                }
            }
        }
    }
}

/// Inactive lexical control union, including the depth-17 refusal frame.
pub const SOURCE_BUDGET_QUOTE_CONTROL_BYTES: usize = bounded_quote_profile::PROFILE.bytes;
pub const SOURCE_BUDGET_QUOTE_LAYOUT_MAX: usize = bounded_quote_profile::PROFILE.max;

#[cfg(test)]
pub(crate) fn independent_quote_capacity() -> (usize, usize) {
    independent_capacity::reconstruct().0
}
#[cfg(test)]
pub(crate) fn independent_quote_capacity_before_nominal() -> (usize, usize) {
    let (now, former_max) = independent_capacity::reconstruct();
    (now.0, former_max)
}

#[cfg(test)]
mod independent_capacity {
    use super::*;
    use crate::quote_capacity_test_math::Inventory;
    use std::{array::IntoIter, convert::Infallible, iter::{Copied, Zip}, num::TryFromIntError,
        ops::{ControlFlow, RangeFull}, slice::{Iter, IterMut}};
    type Dom = &'static Value;
    type Text = &'static str;
    type Refusal = SourceQuoteRefusal;
    type ScalarError = SourceScalarSummaryError;
    type Fixed = SelectionFailure;
    type Metadata = super::super::source_mappings::MetadataRecipe;
    type Representation = (super::super::source_mappings::RepresentationRecipe, HeadWidth, ReadoutContract);
    type Factory = fn(&Value, DecoderWorkload) -> Result<DecoderPlan, ModelError>;
    type Selection = (Factory, Option<Representation>, Option<crate::config_census::CensusCallback>);
    type ShapeRefs = [&'static [u64]; 7];
    type ShapeInput = IntoIter<&'static [u64], 7>;
    type ShapeOutput = IterMut<'static, u64>;
    type ShapeWalk = Zip<ShapeOutput, ShapeInput>;
    type ShapePair = (&'static mut u64, &'static [u64]);
    type ArrayWalk = Iter<'static, Value>;
    type ObjectWalk = serde_json::map::Iter<'static>;
    type ObjectPair = (&'static String, Dom);
    type StringArguments = (Dom, usize, usize, &'static mut usize);

    pub(super) fn reconstruct() -> ((usize, usize), usize) {
        let mut out = Inventory::default();
        // new_bounded: selection then metadata; two backing queries and maps.
        out.call::<(Dom, DecoderWorkload, DecoderExpansionBudget), Selection, Refusal>(1);
        out.call::<(&'static DecoderExpansionBudget, Dom, DecoderWorkload, usize, usize, usize, usize), SourceMetadataEstimate, Refusal>(1);
        out.call::<(Dom, usize), usize, crate::owned_backing::Error>(1);
        out.call::<(), usize, crate::owned_backing::Error>(1);
        out.mapped::<crate::owned_backing::Error, usize, Refusal>(2);
        // operations(1), states(1), validation entries(4), validation(1),
        // factory(5); five terminals, two maps and final guard call rejection.
        out.plain::<(usize, usize), Option<usize>>(1 + 1 + 4 + 1 + 5);
        out.returned::<usize, Refusal>(5);
        out.plain::<(), Refusal>(5 + 2 + 1);
        out.plain::<(Option<usize>,), Option<usize>>(7);
        out.closure::<(&'static usize,), (usize,), Option<usize>>(5);
        out.closure::<(), (usize,), Option<usize>>(2);
        out.plain::<(usize, usize), bool>(1);
        out.value::<Factory>(1); out.value::<Option<Representation>>(1);
        out.value::<Option<crate::config_census::CensusCallback>>(1);
        out.value::<SourceMetadataEstimate>(1); out.value::<usize>(7);

        // preflight_metadata_bounded: root visitor, recipe, layer field/ceiling,
        // phase formula and native conversion. No nested function body here.
        out.call::<StringArguments, (), Refusal>(1);
        out.call::<(Dom,), Metadata, Refusal>(1);
        out.call::<(Dom, Text), u64, Refusal>(1);
        out.call::<(u64, u64), u64, Refusal>(1);
        out.call::<(u64, u64, u64), usize, Refusal>(1);
        out.call::<(u64,), usize, TryFromIntError>(1);
        out.mapped::<TryFromIntError, usize, Refusal>(1);
        out.plain::<(), Refusal>(5 + 1 + 3); // five terminals, conversion, guards
        out.plain::<(u64, u64), bool>(3); out.plain::<(bool, bool), bool>(3);
        out.plain::<(usize, usize), bool>(3);
        // nodes(4), retained strings(5), retained bytes(7), references(1), states(2).
        out.plain::<(usize, usize), Option<usize>>(4 + 5 + 7 + 1 + 2);
        out.returned::<usize, Refusal>(5);
        out.plain::<(Option<usize>,), Option<usize>>(3 + 4 + 6 + 1);
        out.closure::<(), (usize,), Option<usize>>(6);
        out.closure::<(&'static usize,), (usize,), Option<usize>>(7);
        out.closure::<(&'static usize, &'static usize), (usize,), Option<usize>>(1);
        out.plain::<(usize, usize), usize>(4); out.plain::<(u64,), usize>(1);
        // Epsilon lookup: two get calls, fallback closure, as_str and map_or.
        out.plain::<(Dom, Text), Option<Dom>>(2);
        out.plain::<(Option<Dom>,), Option<Dom>>(1);
        out.closure::<(&'static Dom,), (), Option<Dom>>(1);
        out.plain::<(Option<Dom>,), Option<Text>>(1); out.plain::<(Dom,), Option<Text>>(1);
        out.plain::<(Option<Text>, usize), usize>(1); out.plain::<(Text,), usize>(1);
        out.plain::<(Option<usize>, usize), usize>(1);
        out.value::<usize>(9); out.value::<u64>(1); out.value::<Metadata>(1);
        out.value::<Option<usize>>(2 + 2 + 2); // proof locals, Some, None

        // rejected_fixed and conversion; positive, field and phase adapters;
        // dense adapter preserves its separate fixed-core edge and mapped edge.
        out.value::<Fixed>(1); out.plain::<(Fixed,), Refusal>(1);
        out.call::<(u64, u64), u64, Fixed>(1); out.mapped::<Fixed, u64, Refusal>(1);
        out.value::<Refusal>(1);
        out.call::<(Dom, Text), u64, ScalarError>(1);
        out.mapped::<ScalarError, u64, Refusal>(1); out.plain::<(), Refusal>(1);
        out.call::<(u64, u64, u64), usize, ScalarError>(1);
        out.mapped::<ScalarError, usize, Refusal>(1); out.plain::<(), Refusal>(1);
        out.call::<(Dom, DecoderWorkload, DecoderExpansionBudget, HeadWidth, ReadoutContract), (), Fixed>(1);
        out.mapped::<Fixed, (), Refusal>(1); out.value::<Refusal>(1);
        // scalar_phase_operations: mul/add, Option closure, two error producers.
        out.plain::<(u64, u64), Option<u64>>(2); out.returned::<u64, ScalarError>(1);
        out.plain::<(Option<u64>,), Option<u64>>(1);
        out.closure::<(&'static u64,), (u64,), Option<u64>>(1);
        out.call::<(u64,), usize, TryFromIntError>(1);
        out.mapped::<TryFromIntError, usize, ScalarError>(1);
        out.value::<ScalarError>(2 + 1 + 1 + 1); // phase, field, optional, product
        // positive_fixed has two comparisons/OR; nonzero has one comparison.
        out.plain::<(u64, u64), bool>(2 + 1); out.plain::<(bool, bool), bool>(1);
        // scalar_field and optional_field, including the latter's Some binding.
        out.plain::<(Dom, Text), Option<Dom>>(2);
        out.plain::<(Option<Dom>,), Option<u64>>(1); out.plain::<(Dom,), Option<u64>>(2);
        out.returned::<u64, ScalarError>(2); out.value::<Dom>(1);
        // checked_product: iterator, Option fold and residual, terminal, nonzero.
        out.plain::<(&'static [u64],), Iter<'static, u64>>(1); out.value::<Iter<'static, u64>>(1);
        out.plain::<(&'static mut Iter<'static, u64>, u64), Option<u64>>(1);
        out.value::<Option<&'static u64>>(1);
        out.closure::<(), (u64, &'static u64), Option<u64>>(1);
        out.plain::<(u64, u64), Option<u64>>(1); out.option_residual::<u64>(1);
        out.returned::<u64, ScalarError>(1); out.value::<u64>(1);
        out.call::<(u64,), u64, ScalarError>(1);

        // Public summary body (external compiler A/E excluded): mapping, recipe,
        // scalar field and phase. Accessors retain all three max operations and
        // iter/copied/max/unwrap_or, without copying semantic_elements' array.
        out.call::<(Dom, DecoderWorkload), SourceScalarSummary, ScalarError>(1);
        out.plain::<(Dom,), Option<Metadata>>(1); out.returned::<Metadata, ScalarError>(1);
        out.call::<(Dom, Text), u64, ScalarError>(1);
        out.call::<(u64, u64, u64), usize, ScalarError>(1);
        out.value::<SourceScalarSummary>(1); out.value::<Metadata>(1);
        out.value::<ScalarError>(1 + 1); // recipe absence and dense capacity below
        out.plain::<(u64, u64), u64>(3);
        out.plain::<(&'static [u64],), Iter<'static, u64>>(1);
        out.plain::<(Iter<'static, u64>,), Copied<Iter<'static, u64>>>(1);
        out.plain::<(Copied<Iter<'static, u64>>,), Option<u64>>(1);
        out.plain::<(Option<u64>, u64), u64>(1);
        // Dense fixed visitor: one summary/map, nine ceilings and one loop site.
        out.call::<(Dom, DecoderWorkload, HeadWidth, ReadoutContract), SourceScalarSummary, ScalarError>(1);
        out.mapped::<ScalarError, SourceScalarSummary, Fixed>(1);
        out.value::<Fixed>(1); out.value::<SourceScalarSummary>(1);
        out.call::<(u64, u64), u64, Fixed>(9 + 1);
        out.value::<[u64; 7]>(1); out.plain::<([u64; 7],), IntoIter<u64, 7>>(1);
        out.value::<IntoIter<u64, 7>>(1); out.plain::<(&'static mut IntoIter<u64, 7>,), Option<u64>>(1);
        out.value::<u64>(1);
        // dense_scalar_summary: six required and one optional fields, seven
        // nonzero calls, two width products and the shape-loop product site.
        out.call::<(Dom, Text), u64, ScalarError>(6);
        out.call::<(Dom, Text, u64), u64, ScalarError>(1);
        out.call::<(u64,), u64, ScalarError>(7); out.call::<(&'static [u64],), u64, ScalarError>(2 + 1);
        out.plain::<(u64, u64), u64>(1); out.plain::<(u64, u64), bool>(3);
        out.plain::<(bool, bool), bool>(2); out.plain::<(u64, u64), Option<u64>>(2);
        out.returned::<u64, ScalarError>(1); out.plain::<(Option<u64>,), Option<u64>>(1);
        out.closure::<(), (u64,), Option<u64>>(1); out.value::<u64>(13);
        // Actual two rank-2 products; four rank-3 and three rank-4 shapes;
        // output array and seven slice headers. Zip embeds, not duplicates, its
        // IntoIter. Reborrows, unsizing and both conversion edges stay explicit.
        out.value::<[u64; 2]>(2); out.value::<[u64; 3]>(4); out.value::<[u64; 4]>(3);
        out.value::<[u64; 7]>(1); out.value::<ShapeRefs>(1); out.value::<&'static [u64; 2]>(2);
        out.plain::<(&'static [u64; 3], RangeFull), &'static [u64]>(4);
        out.plain::<(&'static [u64; 4], RangeFull), &'static [u64]>(3);
        out.value::<&'static mut [u64; 7]>(1); out.value::<&'static [u64; 7]>(1);
        out.plain::<(&'static mut [u64],), ShapeOutput>(1); out.plain::<(ShapeRefs,), ShapeInput>(1);
        out.plain::<(ShapeOutput, ShapeRefs), ShapeWalk>(1); out.value::<ShapeWalk>(1);
        out.plain::<(&'static mut ShapeWalk,), Option<ShapePair>>(1); out.value::<ShapePair>(1);

        // One strings lexical frame: node increment, four refusal sites, guards,
        // two container arms and their two child edges. Only nesting multiplies.
        let mut strings = Inventory::default();
        strings.plain::<(usize, usize), Option<usize>>(1); strings.returned::<usize, Refusal>(1);
        strings.plain::<(), Refusal>(4); strings.plain::<(usize, usize), bool>(4);
        strings.plain::<(bool, bool), bool>(1); strings.plain::<(&'static String,), usize>(2);
        strings.value::<&'static String>(1); strings.value::<&'static Vec<Value>>(1);
        strings.value::<&'static serde_json::Map<String, Value>>(1);
        strings.plain::<(&'static Vec<Value>,), ArrayWalk>(1);
        strings.plain::<(&'static serde_json::Map<String, Value>,), ObjectWalk>(1);
        strings.value::<ArrayWalk>(1); strings.value::<ObjectWalk>(1);
        strings.plain::<(&'static mut ArrayWalk,), Option<Dom>>(1);
        strings.plain::<(&'static mut ObjectWalk,), Option<ObjectPair>>(1);
        strings.value::<Dom>(1); strings.value::<ObjectPair>(1);
        strings.plain::<(usize, usize), usize>(2); strings.call::<StringArguments, (), Refusal>(2);
        out.repeated(strings, 18); // Includes the depth-17 rejection entry.

        let former_max = out.totals().1;
        // Nominal-only incoming constructor family. Its additive boundary and
        // caller resident are owned by source_work, not a second Budget owner.
        type Quote = ConfigLowererQuote<'static>;
        out.nominal::<Quote>(); out.nominal::<Option<Quote>>();
        out.nominal::<Result<Quote, Refusal>>();
        out.nominal::<ControlFlow<Result<Infallible, Refusal>, Quote>>();
        out.nominal::<Result<Infallible, Refusal>>();
        (out.totals(), former_max)
    }

    #[test]
    fn bounded_budget_every_site_bytes_and_nominal_max_independent() {
        let (actual, _) = reconstruct();
        assert_eq!(actual, (SOURCE_BUDGET_QUOTE_CONTROL_BYTES, SOURCE_BUDGET_QUOTE_LAYOUT_MAX));
    }
}

#[cfg(test)]
#[path = "source_readout_shape_tests.rs"]
mod source_readout_shape_tests;

#[cfg(test)]
mod factory_quote_tests {
    use super::*;
    use serde_json::json;

    fn source() -> Value {
        json!({"model_type":"qwen2", "num_hidden_layers":1, "hidden_size":4,
            "intermediate_size":8, "num_attention_heads":2, "num_key_value_heads":1,
            "vocab_size":7, "max_position_embeddings":8, "hidden_act":"silu",
            "rms_norm_eps":0.000001, "rope_theta":10000,
            "tie_word_embeddings":true, "use_sliding_window":false})
    }

    fn family_source(family: &str, layers: u32) -> Value {
        let mut document = source();
        document["model_type"] = json!(family);
        document["num_hidden_layers"] = json!(layers);
        document["head_dim"] = json!(2);
        if family == "qwen3" {
            document["attention_bias"] = json!(false);
            document["attention_dropout"] = json!(0);
            document["use_cache"] = json!(true);
            document["max_window_layers"] = json!(layers);
        }
        document
    }

    fn limits() -> ConfigLowererLimits {
        ConfigLowererLimits {
            max_operations_per_phase: 128,
            max_string_bytes: 1024,
            max_attribute_nodes: 32768,
            max_retained_strings: 1 << 20,
            max_factory_bytes: 64 << 20,
        }
    }

    fn expansion() -> DecoderExpansionBudget {
        DecoderExpansionBudget {
            max_layers: 8,
            max_feature_width: 128,
            max_attention_heads: 8,
            max_vocabulary: 128,
            max_tensor_elements: 32768,
        }
    }

    fn workload() -> DecoderWorkload {
        DecoderWorkload {
            batch: 1,
            max_input_tokens: 4,
            max_new_tokens: 2,
        }
    }

    fn actual_representation(graph: &crate::DecoderGraph) -> SourcePhaseRepresentationCounts {
        fn attributes(value: &Value, counts: &mut SourcePhaseRepresentationCounts) {
            counts.attribute_nodes += 1;
            match value {
                Value::Object(object) => {
                    counts.attribute_objects += 1;
                    counts.attribute_entries += object.len();
                    for value in object.values() {
                        attributes(value, counts);
                    }
                }
                Value::Array(array) => {
                    for value in array {
                        attributes(value, counts);
                    }
                }
                _ => {}
            }
        }
        let mut counts = SourcePhaseRepresentationCounts {
            operations: graph.operations.len(), operation_dimension_slots: 0,
            input_references: 0, state_records: 0, state_dimension_slots: 0,
            attribute_nodes: 0, attribute_objects: 0, attribute_entries: 0, max_rank: 0,
        };
        for operation in &graph.operations {
            counts.operation_dimension_slots += operation.output_shape.len();
            counts.input_references += operation.inputs.len();
            counts.max_rank = counts.max_rank.max(operation.output_shape.len());
            attributes(&operation.attributes, &mut counts);
        }
        for state in graph.state_inputs.iter().chain(&graph.state_outputs) {
            counts.state_records += 1;
            counts.state_dimension_slots += state.shape.len();
            counts.max_rank = counts.max_rank.max(state.shape.len());
        }
        counts
    }

    fn assert_native_activation_fact(document: &Value, expected: NativeActivationRefusal) {
        let attempts = factory_attempts();
        // Both real quote constructors retain their own registry selection;
        // never synthesize/rebind a representation, callback or source pointer.
        let legacy = ConfigLowererQuote::new(document, workload(), expansion(), limits()).unwrap();
        let bounded = ConfigLowererQuote::new_bounded(document, workload(), expansion(), limits()).unwrap();
        assert_eq!(legacy.native_activation_refusal(), expected);
        assert_eq!(bounded.native_activation_refusal(), expected);
        assert_eq!(factory_attempts(), attempts);
    }

    #[test]
    fn native_activation_refusal_exact_present_strings_on_real_quotes() {
        let long_utf8 = "🦀".repeat(limits().max_string_bytes / "🦀".len());
        assert_eq!(long_utf8.len(), limits().max_string_bytes);
        for family in ["qwen2", "qwen3", "llama"] {
            for activation in ["gelu", "silu ", long_utf8.as_str(), "", "SiLU", "silu"] {
                for explicit_null_scaling in [false, true] {
                    let mut document = family_source(family, 1);
                    document["hidden_act"] = json!(activation);
                    if explicit_null_scaling {
                        document["rope_scaling"] = Value::Null;
                    }
                    let expected = if activation == "silu" {
                        NativeActivationRefusal::NoMismatch
                    } else {
                        NativeActivationRefusal::DefiniteSiluMismatch
                    };
                    assert_native_activation_fact(&document, expected);
                    // Refusal is not wired into the existing success descriptor:
                    // a well-typed mismatching string still has its old byte quote.
                    let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                    let attempts = factory_attempts();
                    assert!(quote.native_success_extra_data_bytes().unwrap().is_some());
                    assert_eq!(factory_attempts(), attempts);
                }
            }
        }
    }

    #[test]
    fn native_activation_refusal_missing_and_non_string_are_not_permission() {
        for family in ["qwen2", "qwen3", "llama"] {
            let mut document = family_source(family, 1);
            document.as_object_mut().unwrap().remove("hidden_act");
            assert_native_activation_fact(&document, NativeActivationRefusal::MissingActivation);
            for quote in [
                ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap(),
                ConfigLowererQuote::new_bounded(&document, workload(), expansion(), limits()).unwrap(),
            ] {
                let attempts = factory_attempts();
                assert!(quote.serialized_census.is_some());
                // Missing is not a refusal here. Preserve the existing typed
                // distinction: Qwen requires activation, Llama defaults it.
                if family == "llama" {
                    assert!(quote.native_success_extra_data_bytes().unwrap().is_some());
                } else {
                    assert_eq!(quote.native_success_extra_data_bytes(), Err(rejected()));
                }
                assert_eq!(factory_attempts(), attempts);
            }
            for activation in [Value::Null, json!(false), json!(0), json!([]), json!({})] {
                document["hidden_act"] = activation;
                assert_native_activation_fact(&document, NativeActivationRefusal::NonStringActivation);
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                // Existing census error mapping remains unchanged. The new leaf
                // does not invoke typed decoding or claim its diagnostic order.
                assert_eq!(quote.native_success_extra_data_bytes(), Err(rejected()));
                assert_eq!(factory_attempts(), attempts);
            }
        }
    }

    #[test]
    fn native_activation_scaling_exits_before_malformed_activation_census() {
        for family in ["qwen2", "qwen3", "llama"] {
            let mut document = family_source(family, 1);
            let attempts = factory_attempts();
            let valid = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            assert!(valid.serialized_census.is_some());
            assert!(valid.serialized_source_census().unwrap().is_some());
            assert!(valid.native_success_extra_data_bytes().unwrap().is_some());
            let mut scaled_valid = document.clone();
            scaled_valid["rope_scaling"] = json!({"rope_type":"linear", "factor":2.0});
            let scaled = ConfigLowererQuote::new(&scaled_valid, workload(), expansion(), limits()).unwrap();
            assert!(scaled.serialized_census.is_some());
            // Qwen2's typed schema omits rope_scaling; Qwen3/Llama include
            // opaque scaling. Do not impose one direct-census result on all.
            assert_eq!(scaled.native_success_extra_data_bytes(), Ok(None));
            document["hidden_act"] = json!(false);
            for quote in [
                ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap(),
                ConfigLowererQuote::new_bounded(&document, workload(), expansion(), limits()).unwrap(),
            ] {
                assert!(quote.serialized_census.is_some());
                assert_eq!(quote.native_activation_refusal(), NativeActivationRefusal::NonStringActivation);
                assert_eq!(quote.serialized_source_census(), Err(crate::config_census::CensusError::InvalidField));
                assert_eq!(quote.native_success_extra_data_bytes(), Err(rejected()));
            }
            document["rope_scaling"] = json!({"rope_type":"linear", "factor":2.0});
            for quote in [
                ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap(),
                ConfigLowererQuote::new_bounded(&document, workload(), expansion(), limits()).unwrap(),
            ] {
                // Real registry retains this callback under scaling. Every
                // family's census visits hidden_act before any scaling field;
                // malformed activation still errors in the direct census.
                // Thus deleting the early profile check cannot pass via None.
                assert!(quote.serialized_census.is_some());
                assert_eq!(quote.serialized_source_census(), Err(crate::config_census::CensusError::InvalidField));
                assert_eq!(quote.native_activation_refusal(), NativeActivationRefusal::UnsupportedProfile);
                assert_eq!(quote.native_success_extra_data_bytes(), Ok(None));
            }
            assert_eq!(factory_attempts(), attempts);
        }
    }

    #[test]
    fn native_activation_refusal_unsupported_profile_through_real_quotes() {
        for family in ["qwen2", "qwen3", "llama"] {
            for scaling in [json!({"rope_type":"linear", "factor":2.0}),
                json!(false), json!(0), json!("linear"), json!([])] {
                let mut document = family_source(family, 1);
                document["rope_scaling"] = scaling;
                document["hidden_act"] = json!("gelu");
                assert_native_activation_fact(&document, NativeActivationRefusal::UnsupportedProfile);
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                assert_eq!(quote.native_success_extra_data_bytes().unwrap(), None);
            }
        }
        // Current unadmitted families cannot produce a quote to query. Do not
        // manufacture an unsupported retained selection or infer factory results.
        for family in ["unknown", "gpt2", "phi3", "gemma4", "qwen3_5"] {
            let mut document = family_source(family, 1);
            document["hidden_act"] = json!("gelu");
            let attempts = factory_attempts();
            assert!(ConfigLowererQuote::new(&document, workload(), expansion(), limits()).is_err());
            assert!(ConfigLowererQuote::new_bounded(&document, workload(), expansion(), limits()).is_err());
            assert_eq!(factory_attempts(), attempts);
        }
    }

    #[test]
    fn native_success_extra_data_matches_independent_registered_fixture_formula() {
        // Existing census tests compare all three typed Deserialize/Serialize
        // routes. Here use real typed Qwen serialization and an independent
        // literal-default Llama fixture oracle (its source type is private).
        fn serialized(family: &str, document: &Value) -> Value {
            match family {
                "qwen2" => serde_json::to_value(
                    <crate::QwenConfig as serde::Deserialize<'_>>::deserialize(document).unwrap()).unwrap(),
                "qwen3" => serde_json::to_value(
                    <crate::Qwen3Config as serde::Deserialize<'_>>::deserialize(document).unwrap()).unwrap(),
                "llama" => {
                    let epsilon = document.get("rms_norm_eps").map(|value| match value {
                        Value::String(text) => text.clone(),
                        Value::Number(number) => number.to_string(),
                        _ => panic!("unexpected fixture epsilon"),
                    }).unwrap_or_else(|| "0.000001".into());
                    json!({
                        "model_type": document["model_type"], "hidden_size": document["hidden_size"],
                        "intermediate_size": document["intermediate_size"],
                        "num_hidden_layers": document["num_hidden_layers"],
                        "num_attention_heads": document["num_attention_heads"],
                        "num_key_value_heads": document.get("num_key_value_heads").unwrap_or(&Value::Null),
                        "vocab_size": document["vocab_size"],
                        "max_position_embeddings": document["max_position_embeddings"],
                        "hidden_act": document.get("hidden_act").and_then(Value::as_str).unwrap_or("silu"),
                        "rms_norm_eps": epsilon, "rope_theta": document.get("rope_theta").and_then(Value::as_u64).unwrap_or(10000),
                        "tie_word_embeddings": document.get("tie_word_embeddings").and_then(Value::as_bool).unwrap_or(false),
                        "head_dim": document.get("head_dim").unwrap_or(&Value::Null),
                        "attention_bias": false, "mlp_bias": false, "attention_dropout": 0.0,
                        "rope_scaling": null, "sliding_window": null,
                        "use_cache": document.get("use_cache").unwrap_or(&Value::Null), "pretraining_tp": null,
                    })
                }
                _ => panic!("unknown fixture"),
            }
        }
        fn census_of(family: &str, document: &Value, typed: &Value) -> crate::config_census::TypedSerializedCensus {
            let mut census = crate::config_census::TypedSerializedCensus {
                root_fields: typed.as_object().unwrap().len(),
                encoded_len: serde_json::to_vec(typed).unwrap().len(), ..Default::default()
            };
            for (key, value) in typed.as_object().unwrap() {
                census.key_utf8_bytes += key.len();
                census.max_token_bytes = census.max_token_bytes.max(serde_json::to_vec(key).unwrap().len());
                match value {
                    Value::String(text) => {
                        census.scalar_string_values += 1;
                        census.scalar_string_payload_bytes += text.len();
                        census.max_token_bytes = census.max_token_bytes.max(serde_json::to_vec(text).unwrap().len());
                    }
                    Value::Array(elements) => {
                        for element in elements {
                            let text = element.as_str().unwrap();
                            census.list_elements += 1;
                            census.list_string_payload_bytes += text.len();
                            census.max_token_bytes = census.max_token_bytes.max(serde_json::to_vec(text).unwrap().len());
                        }
                    }
                    _ => {
                        let length = serde_json::to_vec(value).unwrap().len();
                        census.max_token_bytes = census.max_token_bytes.max(length);
                        if value.is_number() { census.max_numeric_rendered_bytes = census.max_numeric_rendered_bytes.max(length); }
                    }
                }
            }
            for key in ["rms_norm_eps", "attention_dropout"] {
                if key == "attention_dropout" && family != "qwen3" { continue; }
                if let Some(Value::Number(number)) = document.get(key) {
                    census.max_numeric_rendered_bytes = census.max_numeric_rendered_bytes.max(number.to_string().len());
                }
            }
            census
        }
        let escaped = "\"\\\n🦀".repeat(40);
        for family in ["qwen2", "qwen3", "llama"] {
            for layers in [1, 2] {
                for tied in [false, true] {
                    for epsilon in [json!(0.000001), json!("1e-6"), json!(&escaped)] {
                        for list in [Value::Null, json!([]), json!(["full_attention"]), json!(["", &escaped, "full_attention", "x", "y"])] {
                            let mut document = family_source(family, layers);
                            document["tie_word_embeddings"] = json!(tied);
                            document["rms_norm_eps"] = epsilon.clone();
                            if family == "qwen3" { document["layer_types"] = list; }
                            let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                            let attempts = factory_attempts();
                            let actual = quote.native_success_extra_data_bytes().unwrap().unwrap();
                            let census = census_of(family, &document, &serialized(family, &document));
                            let quoted = quote.serialized_source_census().unwrap().unwrap();
                            // Only the independent scalar facts used by A/R/D;
                            // the pre-existing census oracle checks its other fields.
                            assert_eq!((quoted.root_fields, quoted.key_utf8_bytes, quoted.scalar_string_values,
                                quoted.scalar_string_payload_bytes, quoted.list_elements, quoted.list_string_payload_bytes,
                                quoted.encoded_len, quoted.max_token_bytes, quoted.max_numeric_rendered_bytes),
                                (census.root_fields, census.key_utf8_bytes, census.scalar_string_values,
                                census.scalar_string_payload_bytes, census.list_elements, census.list_string_payload_bytes,
                                census.encoded_len, census.max_token_bytes, census.max_numeric_rendered_bytes));
                            let a = census.list_elements;
                            let s = census.scalar_string_payload_bytes + census.list_string_payload_bytes;
                            let k = census.scalar_string_values + a;
                            let q = if a == 0 { 0 } else { 4usize.max(2 * a) };
                            let t = std::mem::size_of::<String>();
                            let r = s + 8 * k + q * t;
                            let overlap = s + 8 * k + 2 * q * t;
                            let n = census.root_fields;
                            assert!(n <= 21);
                            let sd = census.key_utf8_bytes + s;
                            let node = crate::owned_backing::checked_tree_node_bytes::<(String, Value)>().unwrap();
                            let v = sd + a * std::mem::size_of::<Value>() + n * node;
                            let vpeak = sd + a * std::mem::size_of::<Value>() + (2 * n + 1) * node;
                            let output = 8usize.max(2 * census.encoded_len);
                            let output_peak = output + census.encoded_len;
                            let l = 4usize.max(n) * std::mem::size_of::<(&String, &Value)>();
                            let x = if census.max_token_bytes <= 128 { 128 } else { 3 * census.max_token_bytes };
                            let scratch = x.max(8usize.max(census.max_numeric_rendered_bytes));
                            let d = [vpeak, v + 8 + l, v + l + output_peak + scratch, output + 64].into_iter().max().unwrap();
                            assert_eq!(native_success_typed_retention_bytes(quoted).unwrap(), (r, overlap));
                            assert_eq!(native_success_digest_workspace_bytes(quoted).unwrap(), Some(d));
                            let b = quote.representation_retained_bytes().unwrap().unwrap();
                            let bb = quote.representation_builder_backing_bytes().unwrap().unwrap();
                            let w = quote.representation_validation_workspace_bytes().unwrap().unwrap();
                            assert_eq!(actual, [overlap, r + d, r + 64 + bb, r + 64 + b + w].into_iter().max().unwrap());
                            assert_eq!(factory_attempts(), attempts);
                            // These are arithmetic fixtures, not semantic-acceptance
                            // or measured-peak claims (escaped epsilon may be invalid).
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn native_success_extra_data_support_and_factory_separation() {
        for family in ["qwen2", "qwen3", "llama"] {
            let document = family_source(family, 1);
            let mut quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            let attempts = factory_attempts();
            assert!(quote.native_success_extra_data_bytes().unwrap().is_some());
            let original = quote.representation;
            let (recipe, _, _) = quote.representation.as_mut().unwrap();
            let super::super::source_mappings::RepresentationRecipe::SharedDenseUnscaled {
                qk_norm, attention_bias, ..
            } = recipe;
            *qk_norm = true;
            *attention_bias = true;
            assert_eq!(quote.native_success_extra_data_bytes().unwrap(), None);
            quote.representation = original;
            let (recipe, _, _) = quote.representation.as_mut().unwrap();
            let super::super::source_mappings::RepresentationRecipe::SharedDenseUnscaled { family, .. } = recipe;
            *family = "future_family";
            assert_eq!(quote.native_success_extra_data_bytes().unwrap(), None);
            quote.representation = original;
            let (recipe, _, _) = quote.representation.as_mut().unwrap();
            let super::super::source_mappings::RepresentationRecipe::SharedDenseUnscaled { adapter, .. } = recipe;
            *adapter = "future_adapter";
            assert_eq!(quote.native_success_extra_data_bytes().unwrap(), None);
            quote.representation = original;
            quote.serialized_census = None;
            assert_eq!(quote.native_success_extra_data_bytes().unwrap(), None);
            // Fresh genuine quote removes the overlaid missing-callback mask.
            // Malformed activation also discriminates the early profile check
            // from later representation getters, which independently yield None.
            let mut malformed = document.clone();
            malformed["hidden_act"] = json!(false);
            let mut quote = ConfigLowererQuote::new(&malformed, workload(), expansion(), limits()).unwrap();
            assert!(quote.serialized_census.is_some());
            assert_eq!(quote.serialized_source_census(), Err(crate::config_census::CensusError::InvalidField));
            assert_eq!(quote.native_success_extra_data_bytes(), Err(rejected()));
            // Synthetic retained-selection perturbation, not a registry/factory
            // claim: removing the early check now exposes the census error.
            quote.representation = None;
            assert_eq!(quote.native_activation_refusal(), NativeActivationRefusal::UnsupportedProfile);
            assert_eq!(quote.native_success_extra_data_bytes().unwrap(), None);
            assert_eq!(factory_attempts(), attempts);
            for scaling in [json!({"rope_type":"linear", "factor":2.0}), json!(false), json!(0)] {
                let mut scaled = document.clone();
                scaled["rope_scaling"] = scaling;
                let quote = ConfigLowererQuote::new(&scaled, workload(), expansion(), limits()).unwrap();
                assert_eq!(quote.native_success_extra_data_bytes().unwrap(), None);
                assert_eq!(factory_attempts(), attempts);
            }
            let mut malformed = document;
            malformed["hidden_act"] = json!(false);
            let quote = ConfigLowererQuote::new(&malformed, workload(), expansion(), limits()).unwrap();
            assert_eq!(quote.native_success_extra_data_bytes(), Err(rejected()));
            assert_eq!(factory_attempts(), attempts);
        }
    }

    #[test]
    fn native_success_digest_workspace_root_field_profile_boundary() {
        fn root21(_: &Value) -> Result<Option<crate::config_census::TypedSerializedCensus>, crate::config_census::CensusError> {
            Ok(Some(crate::config_census::TypedSerializedCensus { root_fields: 21, encoded_len: 2, ..Default::default() }))
        }
        fn root22(_: &Value) -> Result<Option<crate::config_census::TypedSerializedCensus>, crate::config_census::CensusError> {
            Ok(Some(crate::config_census::TypedSerializedCensus {
                root_fields: 22, key_utf8_bytes: usize::MAX, encoded_len: usize::MAX, ..Default::default()
            }))
        }
        fn overflow(_: &Value) -> Result<Option<crate::config_census::TypedSerializedCensus>, crate::config_census::CensusError> {
            Ok(Some(crate::config_census::TypedSerializedCensus { root_fields: 21, encoded_len: usize::MAX, ..Default::default() }))
        }
        fn failed(_: &Value) -> Result<Option<crate::config_census::TypedSerializedCensus>, crate::config_census::CensusError> {
            Err(crate::config_census::CensusError::Overflow)
        }
        let document = source();
        let mut quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
        let attempts = factory_attempts();
        // Synthetic private callback inputs test the pinned arithmetic domain,
        // not a caller layout, registry extension or admission certificate.
        quote.serialized_census = Some(root21);
        assert!(quote.native_success_extra_data_bytes().unwrap().is_some());
        assert!(native_success_digest_workspace_bytes(root21(&document).unwrap().unwrap()).unwrap().is_some());
        quote.serialized_census = Some(root22);
        assert_eq!(quote.native_success_extra_data_bytes().unwrap(), None);
        assert_eq!(native_success_digest_workspace_bytes(root22(&document).unwrap().unwrap()).unwrap(), None);
        quote.serialized_census = Some(overflow);
        assert_eq!(quote.native_success_extra_data_bytes(), Err(rejected()));
        quote.serialized_census = Some(failed);
        assert_eq!(quote.native_success_extra_data_bytes(), Err(rejected()));
        assert_eq!(factory_attempts(), attempts);
    }

    #[test]
    fn native_success_typed_retention_list_growth_and_no_double_count() {
        for elements in [0, 1, 2, 3, 4, 5, 16] {
            let census = crate::config_census::TypedSerializedCensus {
                scalar_string_values: 3, scalar_string_payload_bytes: 17,
                list_elements: elements, list_string_payload_bytes: elements * 7,
                // Inclusive count is deliberately not an extra source of k.
                string_values: 3 + elements, ..Default::default()
            };
            let q = if elements == 0 { 0 } else { 4usize.max(2 * elements) };
            let strings = 17 + elements * 7 + 8 * (3 + elements);
            let vector = q * std::mem::size_of::<String>();
            assert_eq!(native_success_typed_retention_bytes(census).unwrap(), (strings + vector, strings + 2 * vector));
            let unrelated = crate::config_census::TypedSerializedCensus { string_values: usize::MAX, ..census };
            assert_eq!(native_success_typed_retention_bytes(unrelated).unwrap(), native_success_typed_retention_bytes(census).unwrap());
        }
    }

    #[test]
    fn native_success_typed_retention_checked_overflow() {
        let zero = crate::config_census::TypedSerializedCensus::default();
        let t = std::mem::size_of::<String>();
        for census in [
            crate::config_census::TypedSerializedCensus { scalar_string_payload_bytes: usize::MAX, list_string_payload_bytes: 1, ..zero },
            crate::config_census::TypedSerializedCensus { scalar_string_values: usize::MAX, list_elements: 1, ..zero },
            crate::config_census::TypedSerializedCensus { scalar_string_values: usize::MAX / 8 + 1, ..zero },
            crate::config_census::TypedSerializedCensus { list_elements: usize::MAX / 2 + 1, ..zero },
            crate::config_census::TypedSerializedCensus { list_elements: usize::MAX / (2 * t) + 1, ..zero },
            crate::config_census::TypedSerializedCensus { list_elements: usize::MAX / (4 * t) + 1, ..zero },
            crate::config_census::TypedSerializedCensus { scalar_string_payload_bytes: usize::MAX - 8, list_elements: 1, ..zero },
            crate::config_census::TypedSerializedCensus { scalar_string_payload_bytes: usize::MAX, scalar_string_values: 1, ..zero },
        ] {
            assert_eq!(native_success_typed_retention_bytes(census), Err(rejected()));
        }
    }

    #[test]
    fn native_success_digest_workspace_checked_component_overflow() {
        let zero = crate::config_census::TypedSerializedCensus::default();
        for census in [
            crate::config_census::TypedSerializedCensus { key_utf8_bytes: usize::MAX, scalar_string_payload_bytes: 1, ..zero },
            crate::config_census::TypedSerializedCensus { list_elements: usize::MAX, ..zero },
            crate::config_census::TypedSerializedCensus { root_fields: 1, key_utf8_bytes: usize::MAX, ..zero },
            crate::config_census::TypedSerializedCensus { key_utf8_bytes: usize::MAX, ..zero },
            crate::config_census::TypedSerializedCensus { encoded_len: usize::MAX, ..zero },
            crate::config_census::TypedSerializedCensus { encoded_len: usize::MAX / 3 + 1, ..zero },
            crate::config_census::TypedSerializedCensus { max_token_bytes: usize::MAX, ..zero },
            crate::config_census::TypedSerializedCensus { max_numeric_rendered_bytes: usize::MAX, ..zero },
        ] {
            assert_eq!(native_success_digest_workspace_bytes(census), Err(rejected()));
        }
        let node = crate::owned_backing::checked_tree_node_bytes::<(String, Value)>().unwrap();
        for (n, encoded, token, numeric) in [(0, 0, 128, 0), (21, 4, 129, 8), (21, 5, 128, 1024)] {
            let census = crate::config_census::TypedSerializedCensus {
                root_fields: n, encoded_len: encoded, max_token_bytes: token,
                max_numeric_rendered_bytes: numeric, ..zero
            };
            let q = 8usize.max(2 * encoded);
            let l = 4usize.max(n) * std::mem::size_of::<(&String, &Value)>();
            let scratch = (if token <= 128 { 128 } else { 3 * token }).max(8usize.max(numeric));
            let expected = [(2 * n + 1) * node, n * node + 8 + l,
                n * node + l + q + encoded + scratch, q + 64].into_iter().max().unwrap();
            assert_eq!(native_success_digest_workspace_bytes(census).unwrap(), Some(expected));
        }
        // Every D composition branch is checked even if value_peak already wins.
        assert_eq!(native_success_digest_peak_bytes(usize::MAX, 0, 0, 0, 0, 0).unwrap(), usize::MAX);
        for (v, l, q, qp, scratch) in [
            (usize::MAX, 0, 0, 0, 0), (0, usize::MAX, 0, 0, 0),
            (0, 0, 0, usize::MAX, 1), (0, 0, 0, 1, usize::MAX),
            (0, 0, usize::MAX, 0, 0),
        ] {
            assert_eq!(native_success_digest_peak_bytes(usize::MAX, v, l, q, qp, scratch), Err(rejected()));
        }
    }

    #[test]
    fn native_success_extra_data_checked_composition_branches() {
        for (r, a, d, b, bb, w) in [
            (1usize, 1000usize, 2usize, 3usize, 4usize, 5usize),
            (10, 11, 1000, 3, 4, 5), (10, 11, 12, 3, 1000, 5),
            (10, 11, 12, 1000, 4, 1000),
        ] {
            assert_eq!(native_success_extra_data_bytes(r, a, d, b, bb, w).unwrap(),
                [a, r + d, r + 64 + bb, r + 64 + b + w].into_iter().max().unwrap());
        }
        assert_eq!(native_success_extra_data_bytes(0, usize::MAX, 0, 0, 0, 0).unwrap(), usize::MAX);
        // A is already maximal: none of the other candidates may be skipped.
        for (r, d, b, bb, w) in [
            (usize::MAX, 1, 0, 0, 0), // R+D
            (0, 0, 0, usize::MAX, 0), // R+64+BB
            (0, 0, usize::MAX, 0, 0), // R+64+B+W: B
            (0, 0, 0, 0, usize::MAX), // R+64+B+W: W
            (usize::MAX - 63, 0, 0, 0, 0), // retained/header addition
        ] {
            assert_eq!(native_success_extra_data_bytes(r, usize::MAX, d, b, bb, w), Err(rejected()));
        }
    }

    #[test]
    fn representation_validation_workspace_matches_independent_fixture_components() {
        let na = crate::owned_backing::checked_tree_node_bytes::<(String, ())>().unwrap();
        let nh = crate::owned_backing::checked_tree_node_bytes::<(String, Vec<u64>)>().unwrap();
        let nk = crate::owned_backing::checked_tree_node_bytes::<((Option<u64>, crate::StateKind), ())>().unwrap();
        let nt = crate::owned_backing::checked_tree_node_bytes::<((Option<u64>, crate::StateKind), (Vec<u64>, u64))>().unwrap();
        let nu = crate::owned_backing::checked_tree_node_bytes::<(u64, ())>().unwrap();
        let nv = crate::owned_backing::checked_tree_node_bytes::<(String, Value)>().unwrap();
        let u = std::mem::size_of::<u64>();
        let h = std::mem::size_of::<String>();
        let long = format!("0.{}1", "0".repeat(200));
        for family in ["qwen2", "qwen3", "llama"] {
            for layers in [1, 2, 10, 11, 101] {
                for tied in [false, true] {
                    for epsilon in [json!(&long), json!("1e-6"), json!(0.000001)] {
                        let mut document = family_source(family, layers);
                        document["tie_word_embeddings"] = json!(tied);
                        document["rms_norm_eps"] = epsilon;
                        let mut large = expansion();
                        large.max_layers = 128;
                        let mut roomy = limits();
                        roomy.max_operations_per_phase = 4096;
                        roomy.max_attribute_nodes = 1 << 20;
                        roomy.max_retained_strings = 1 << 24;
                        roomy.max_factory_bytes = 1 << 30;
                        let quote = ConfigLowererQuote::new(&document, workload(), large, roomy).unwrap();
                        let attempts = factory_attempts();
                        let workspace = quote.representation_validation_workspace_bytes().unwrap().unwrap();
                        let bounds = quote.representation_string_bounds().unwrap().unwrap();
                        let quoted_counts = quote.representation_counts().unwrap().unwrap();
                        assert_eq!(factory_attempts(), attempts);
                        let plan = quote.construct().unwrap();
                        // Fixture walker and ordinary test arithmetic, independent
                        // of production scalar formulas; NOT a peak measurement.
                        let digits = (layers - 1).to_string().len();
                        let z = |n: usize| 2 * n + 1;
                        let mut expected = bounds.phase_payload_bytes.iter().sum::<usize>();
                        let mut actual_payload_floor = 0;
                        for (index, graph) in [&plan.prefill, &plan.decode].into_iter().enumerate() {
                            let count = actual_representation(graph);
                            assert_eq!(quoted_counts[index], count);
                            let o = graph.operations.len();
                            let r = graph.state_inputs.len() + graph.state_outputs.len();
                            let d = count.operation_dimension_slots + count.state_dimension_slots;
                            let e = count.attribute_entries;
                            let j = count.attribute_objects;
                            let s = bounds.phase_payload_bytes[index];
                            let actual = emitted_strings(graph);
                            let actual_s = actual.identifier_bytes + actual.key_bytes + actual.value_bytes;
                            assert!(actual_s <= s);
                            let components = |s: usize| [
                                (z(o + r + 4) + 2 * z(r)) * na + z(o + r) * nh
                                    + 2 * z(r) * nk + 3 * s + 2 * d * u + 4 * h + 69,
                                z(r) * nt + d * u,
                                2 * 4usize.max(2 * o) * u + o.max(48) * u + z(o) * nu,
                                48 * digits + 1754,
                                4 * std::mem::size_of::<&crate::ModelOperation>(),
                                (2 * e + j) * nv + s + d * u,
                                23 * nv + 239,
                            ];
                            let oracle = components(s);
                            assert_eq!(representation_validation_graph_workspace_bytes(count, s).unwrap(), oracle[0]);
                            assert_eq!(representation_validation_transition_workspace_bytes(count).unwrap(), oracle[1]);
                            assert_eq!(representation_validation_layer_workspace_bytes(o).unwrap(), oracle[2]);
                            assert_eq!(representation_validation_format_workspace_bytes(digits).unwrap(), oracle[3]);
                            assert_eq!(representation_validation_tail_workspace_bytes(count, s).unwrap(), oracle[5]);
                            expected += oracle.iter().sum::<usize>();
                            actual_payload_floor += actual_s + components(actual_s).iter().sum::<usize>();
                        }
                        assert_eq!(workspace, expected, "{family}, layers={layers}, tied={tied}");
                        assert!(workspace >= actual_payload_floor);
                    }
                }
            }
        }
    }

    #[test]
    fn representation_validation_workspace_support_and_factory_separation() {
        for family in ["qwen2", "qwen3", "llama"] {
            let mut document = family_source(family, 1);
            let baseline = ConfigLowererQuote::new(&document, workload(), expansion(), limits())
                .unwrap().representation_validation_workspace_bytes().unwrap().unwrap();
            for bias in [false, true] {
                document["attention_bias"] = json!(bias);
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                assert_eq!(quote.representation_validation_workspace_bytes().unwrap(), Some(baseline));
                assert_eq!(factory_attempts(), attempts);
            }
            for scaling in [json!({"rope_type":"linear", "factor":2.0}), json!(false), json!(0)] {
                document["rope_scaling"] = scaling;
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                assert_eq!(quote.representation_validation_workspace_bytes().unwrap(), None);
                assert_eq!(factory_attempts(), attempts);
            }
            document["rope_scaling"] = Value::Null;
            let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            let attempts = factory_attempts();
            assert_eq!(quote.representation_validation_workspace_bytes().unwrap(), Some(baseline));
            assert_eq!(factory_attempts(), attempts);
            document.as_object_mut().unwrap().remove("rms_norm_eps");
            let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            let attempts = factory_attempts();
            assert_eq!(quote.representation_validation_workspace_bytes().unwrap().is_some(), family == "llama");
            assert_eq!(factory_attempts(), attempts);
            for epsilon in [Value::Null, json!(true), json!([]), json!({})] {
                document["rms_norm_eps"] = epsilon;
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                assert_eq!(quote.representation_validation_workspace_bytes().unwrap(), None);
                assert_eq!(factory_attempts(), attempts);
            }
            for epsilon in [json!(0), json!(-1), json!("not a decimal")] {
                document["rms_norm_eps"] = epsilon;
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                assert!(quote.representation_validation_workspace_bytes().unwrap().is_some());
                assert_eq!(factory_attempts(), attempts);
                assert!(quote.construct().is_err());
            }
            document["rms_norm_eps"] = json!(0.000001);
            let mut quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            let (recipe, _, _) = quote.representation.as_mut().unwrap();
            let super::super::source_mappings::RepresentationRecipe::SharedDenseUnscaled {
                qk_norm, attention_bias, ..
            } = recipe;
            *qk_norm = true;
            *attention_bias = true;
            let attempts = factory_attempts();
            assert_eq!(quote.representation_validation_workspace_bytes().unwrap(), None);
            quote.representation = None;
            assert_eq!(quote.representation_validation_workspace_bytes().unwrap(), None);
            assert_eq!(factory_attempts(), attempts);
        }
    }

    #[test]
    fn representation_validation_workspace_layer_index_digit_boundaries() {
        for layers in [0u64, 1, 2, 9, 10, 11, 99, 100, 101, 999, 1000, 1001,
            u64::from(u32::MAX), u64::MAX] {
            let expected = if layers == 0 { 1 } else { (layers - 1).to_string().len() };
            let digits = representation_layer_index_digits(layers).unwrap();
            assert_eq!(digits, expected);
            assert_eq!(representation_validation_format_workspace_bytes(digits).unwrap(), 48 * expected + 1754);
        }
        let document = source();
        let mut too_many = source();
        too_many["num_hidden_layers"] = json!(u64::from(u32::MAX) + 1);
        let mut quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
        quote.document = &too_many;
        let attempts = factory_attempts();
        assert!(quote.representation_validation_workspace_bytes().is_err());
        assert_eq!(factory_attempts(), attempts);
    }

    #[test]
    fn representation_validation_workspace_checked_components_and_phase_sum() {
        let zero = SourcePhaseRepresentationCounts {
            operations: 0, operation_dimension_slots: 0, input_references: 0,
            state_records: 0, state_dimension_slots: 0, attribute_nodes: 0,
            attribute_objects: 0, attribute_entries: 0, max_rank: 0,
        };
        let check_error = |result: Result<usize, ModelError>| {
            assert_eq!(result.unwrap_err().to_string(), rejected().to_string());
        };
        assert_eq!(validation_workspace_node_count(0).unwrap(), 1);
        assert_eq!(validation_workspace_node_count(7).unwrap(), 15);
        check_error(validation_workspace_node_count(usize::MAX));
        check_error(validation_workspace_node_count(usize::MAX / 2 + 1));
        for count in [
            SourcePhaseRepresentationCounts { operations: usize::MAX, ..zero },
            SourcePhaseRepresentationCounts { state_records: usize::MAX, ..zero },
            SourcePhaseRepresentationCounts { operations: usize::MAX - 3, ..zero },
            SourcePhaseRepresentationCounts { operation_dimension_slots: usize::MAX, ..zero },
            SourcePhaseRepresentationCounts { operation_dimension_slots: usize::MAX, state_dimension_slots: 1, ..zero },
        ] {
            check_error(representation_validation_graph_workspace_bytes(count, 0));
        }
        check_error(representation_validation_graph_workspace_bytes(zero, usize::MAX));
        check_error(representation_validation_graph_workspace_bytes(zero, usize::MAX / 3));
        for count in [
            SourcePhaseRepresentationCounts { state_records: usize::MAX, ..zero },
            SourcePhaseRepresentationCounts { operation_dimension_slots: usize::MAX, ..zero },
            SourcePhaseRepresentationCounts {
                operation_dimension_slots: usize::MAX / std::mem::size_of::<u64>(), ..zero
            },
            SourcePhaseRepresentationCounts { operation_dimension_slots: usize::MAX, state_dimension_slots: 1, ..zero },
        ] {
            check_error(representation_validation_transition_workspace_bytes(count));
        }
        for operations in [usize::MAX, usize::MAX / 2, usize::MAX / 4] {
            check_error(representation_validation_layer_workspace_bytes(operations));
        }
        check_error(representation_validation_format_workspace_bytes(usize::MAX));
        check_error(representation_validation_format_workspace_bytes(usize::MAX / 48));
        for count in [
            SourcePhaseRepresentationCounts { attribute_entries: usize::MAX, ..zero },
            SourcePhaseRepresentationCounts { attribute_entries: usize::MAX / 2, attribute_objects: 2, ..zero },
            SourcePhaseRepresentationCounts { attribute_objects: usize::MAX, ..zero },
            SourcePhaseRepresentationCounts { operation_dimension_slots: usize::MAX, ..zero },
            SourcePhaseRepresentationCounts { operation_dimension_slots: usize::MAX, state_dimension_slots: 1, ..zero },
        ] {
            check_error(representation_validation_tail_workspace_bytes(count, 0));
        }
        assert_eq!(representation_validation_tail_workspace_bytes(zero, usize::MAX).unwrap(), usize::MAX);
        check_error(representation_validation_tail_workspace_bytes(
            SourcePhaseRepresentationCounts { attribute_objects: 1, ..zero }, usize::MAX,
        ));
        // P/Jtail have no variable input or caller layout. Check their exact
        // constants and their checked contribution to a final overflowing sum.
        let nv = crate::owned_backing::checked_tree_node_bytes::<(String, Value)>().unwrap();
        let p = string_byte_product(4, std::mem::size_of::<&crate::ModelOperation>()).unwrap();
        let jtail = string_byte_sum(&[string_byte_product(23, nv).unwrap(), 239]).unwrap();
        assert_eq!(p, 4 * std::mem::size_of::<&crate::ModelOperation>());
        assert_eq!(jtail, 23 * nv + 239);
        check_error(string_byte_sum(&[usize::MAX, p]));
        check_error(string_byte_sum(&[usize::MAX, jtail]));
        let payload = usize::MAX / 8;
        let phase = string_byte_sum(&[
            representation_validation_graph_workspace_bytes(zero, payload).unwrap(),
            representation_validation_transition_workspace_bytes(zero).unwrap(),
            representation_validation_layer_workspace_bytes(0).unwrap(),
            representation_validation_format_workspace_bytes(1).unwrap(),
            p,
            representation_validation_tail_workspace_bytes(zero, payload).unwrap(),
            jtail,
        ]).unwrap();
        assert!(phase > payload);
        // Each phase fits; only the complete two-phase W overflows. No allocation.
        check_error(representation_validation_workspace_bytes([zero; 2], [payload; 2], 1));
        let invalid = SourcePhaseRepresentationCounts { attribute_entries: usize::MAX, ..zero };
        check_error(representation_validation_workspace_bytes([invalid, zero], [0; 2], 1));
        check_error(representation_validation_workspace_bytes([zero, invalid], [0; 2], 1));
        check_error(representation_validation_workspace_bytes([zero; 2], [0; 2], usize::MAX));
    }

    #[test]
    fn representation_builder_backing_bytes_dominates_retained_census_lazily() {
        let long = format!("0.{}1", "0".repeat(200));
        for family in ["qwen2", "qwen3", "llama"] {
            for layers in [1, 2, 10, 11] {
                for tied in [false, true] {
                    for epsilon in [json!("0.000001"), json!(&long), json!("1e-6"),
                        json!(1e-200), json!(1e200), json!(0.000001)] {
                        let mut document = family_source(family, layers);
                        document["tie_word_embeddings"] = json!(tied);
                        document["rms_norm_eps"] = epsilon;
                        let mut large = expansion();
                        large.max_layers = 16;
                        let mut roomy = limits();
                        roomy.max_operations_per_phase = 512;
                        let quote = ConfigLowererQuote::new(&document, workload(), large, roomy).unwrap();
                        let attempts = factory_attempts();
                        let builder = quote.representation_builder_backing_bytes().unwrap().unwrap();
                        let retained = quote.representation_retained_bytes().unwrap().unwrap();
                        let strings = quote.representation_string_bounds().unwrap().unwrap();
                        let counts = quote.representation_counts().unwrap().unwrap();
                        assert_eq!(factory_attempts(), attempts);
                        let old_array = (counts[0].operations * std::mem::size_of::<crate::ModelOperation>())
                            .max(counts[1].operations * std::mem::size_of::<crate::ModelOperation>())
                            .max(counts[0].state_records * std::mem::size_of::<crate::StateTensor>())
                            .max(counts[1].state_records * std::mem::size_of::<crate::StateTensor>());
                        assert_eq!(builder, retained + 3 * strings.builder_temporary_payload_bytes
                            + 8 * 54 + 29 * std::mem::size_of::<u64>() + old_array);
                        let plan = quote.construct().unwrap();
                        // Independent retained-owner walker, NOT a peak measurement.
                        let actual = std::mem::size_of::<DecoderPlan>()
                            + plan.checked_owned_backing_bytes(usize::MAX).unwrap();
                        assert!(builder >= retained && retained >= actual,
                            "{family}, layers={layers}, tied={tied}: {builder}, {retained}, {actual}");
                        assert_eq!(counts, [actual_representation(&plan.prefill), actual_representation(&plan.decode)]);
                    }
                }
            }
        }
    }

    #[test]
    fn representation_builder_backing_bytes_support_defaults_types_and_recipe_binding() {
        for family in ["qwen2", "qwen3", "llama"] {
            let mut document = family_source(family, 1);
            let baseline = ConfigLowererQuote::new(&document, workload(), expansion(), limits())
                .unwrap().representation_builder_backing_bytes().unwrap().unwrap();
            // Registered recipe, not a caller-controlled attention_bias flag.
            for bias in [false, true] {
                document["attention_bias"] = json!(bias);
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                assert_eq!(quote.representation_builder_backing_bytes().unwrap(), Some(baseline));
                assert_eq!(factory_attempts(), attempts);
            }
            for scaling in [json!({"rope_type":"linear", "factor":2.0}), json!(false), json!(0)] {
                document["rope_scaling"] = scaling;
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                assert_eq!(quote.representation_builder_backing_bytes().unwrap(), None);
                assert_eq!(factory_attempts(), attempts);
            }
            document["rope_scaling"] = Value::Null;
            let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            assert_eq!(quote.representation_builder_backing_bytes().unwrap(), Some(baseline));
            document.as_object_mut().unwrap().remove("rms_norm_eps");
            let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            let attempts = factory_attempts();
            assert_eq!(quote.representation_builder_backing_bytes().unwrap().is_some(), family == "llama");
            assert_eq!(factory_attempts(), attempts);
            for invalid in [Value::Null, json!(true), json!([]), json!({})] {
                document["rms_norm_eps"] = invalid;
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                assert_eq!(quote.representation_builder_backing_bytes().unwrap(), None);
                assert_eq!(factory_attempts(), attempts);
            }
            for epsilon in [json!(0), json!(-1), json!("not a decimal")] {
                document["rms_norm_eps"] = epsilon;
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                assert!(quote.representation_builder_backing_bytes().unwrap().is_some());
                assert_eq!(factory_attempts(), attempts);
                assert!(quote.construct().is_err());
            }
            document["rms_norm_eps"] = json!(0.000001);
            let mut quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            let (recipe, _, _) = quote.representation.as_mut().unwrap();
            let super::super::source_mappings::RepresentationRecipe::SharedDenseUnscaled {
                qk_norm, attention_bias, ..
            } = recipe;
            *qk_norm = true;
            *attention_bias = true;
            let attempts = factory_attempts();
            assert_eq!(quote.representation_builder_backing_bytes().unwrap(), None);
            quote.representation = None;
            assert_eq!(quote.representation_builder_backing_bytes().unwrap(), None);
            assert_eq!(factory_attempts(), attempts);
        }
    }

    #[test]
    fn representation_builder_fixed_format_capacities_and_byte_growth() {
        // Actual capacities support the fixed-template source proof; these are
        // not allocator instrumentation or observations of a factory peak.
        let mut indices = vec![0u32, 1, u32::MAX];
        for power in [10u32, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000, 1000000000] {
            indices.extend([power - 1, power, power + 1]);
        }
        for index in indices {
            let stem = format!("model.layers.{index}.self_attn.q_proj");
            for formatted in [
                format!("layer.{index}.attention_output"),
                format!("state.layer.{index}.key"),
                format!("model.layers.{index}.input_layernorm.weight"),
                format!("model.layers.{index}.post_attention_layernorm.weight"),
                format!("model.layers.{index}.self_attn.q_norm.weight"),
                format!("model.layers.{index}.self_attn.k_norm.weight"),
                format!("{stem}.weight"), format!("{stem}.bias"),
                format!("{index}"), format!("{}", "input.hidden"),
            ] {
                assert!(formatted.capacity() <= (2 * formatted.len()).max(8));
            }
            for suffix in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
                let path = format!("model.layers.{index}.{suffix}");
                let weight = format!("{path}.weight");
                let bias = format!("{path}.bias");
                for formatted in [&path, &weight, &bias] {
                    assert!(formatted.capacity() <= (2 * formatted.len()).max(8));
                }
            }
            let digits = index.to_string();
            for parts in [
                ["model.layers.", digits.as_str(), ".self_attn.q_norm.weight"],
                [stem.as_str(), ".weight", ""],
                [digits.as_str(), "", ""],
            ] {
                let length: usize = parts.iter().map(|part| part.len()).sum();
                for initial in [0, parts[0].len(), 2 * parts[0].len()] {
                    assert!(initial <= 2 * length);
                    let mut buffer = String::with_capacity(initial);
                    for part in parts {
                        let old = buffer.capacity();
                        std::fmt::Write::write_str(&mut buffer, part).unwrap();
                        if buffer.capacity() != old {
                            assert!(old < buffer.len());
                            assert!(old + buffer.capacity() <= 3 * length + 8);
                        }
                    }
                    assert!(buffer.capacity() <= 3 * length + 8);
                }
            }
        }
    }

    #[test]
    fn representation_builder_typed_vec_push_old_backing_inequality() {
        fn pushes<T: Clone>(sample: &T) {
            let size = std::mem::size_of::<T>();
            assert!(size >= 2);
            for eventual in [2, 3, 4, 5, 7, 8, 9, 31, 32, 33, 1024] {
                let mut values = Vec::new();
                for _ in 0..eventual {
                    let old = values.capacity();
                    values.push(sample.clone());
                    if old != values.capacity() {
                        assert!(old < values.len());
                        assert!(old * size < eventual * size);
                        // B pays new array (<= twice eventual length); A pays old.
                        assert!(values.capacity() <= 2 * eventual);
                        assert!((old + values.capacity()) * size <= 3 * eventual * size);
                    }
                }
                assert!(values.capacity() <= 2 * values.len());
            }
        }
        let document = source();
        let plan = ConfigLowererQuote::new(&document, workload(), expansion(), limits())
            .unwrap().construct().unwrap();
        pushes(&plan.prefill.operations[0]);
        pushes(&plan.prefill.state_outputs[0]);
    }

    #[test]
    fn representation_builder_backing_bytes_checked_overflow() {
        let zero = SourcePhaseRepresentationCounts {
            operations: 0, operation_dimension_slots: 0, input_references: 0,
            state_records: 0, state_dimension_slots: 0, attribute_nodes: 0,
            attribute_objects: 0, attribute_entries: 0, max_rank: 0,
        };
        let constant = 8 * 54 + 29 * std::mem::size_of::<u64>();
        assert_eq!(representation_builder_backing_bytes(0, 0, [zero; 2]).unwrap(), constant);
        for (retained, temporary, counts) in [
            (usize::MAX, 0, [zero; 2]),
            (0, usize::MAX, [zero; 2]),
            (0, usize::MAX / 3, [zero; 2]),
            (usize::MAX - constant, 1, [zero; 2]),
            (0, 0, [SourcePhaseRepresentationCounts { operations: usize::MAX, ..zero }, zero]),
            (0, 0, [zero, SourcePhaseRepresentationCounts { operations: usize::MAX, ..zero }]),
            (0, 0, [SourcePhaseRepresentationCounts { state_records: usize::MAX, ..zero }, zero]),
            (0, 0, [zero, SourcePhaseRepresentationCounts { state_records: usize::MAX, ..zero }]),
        ] {
            let error = representation_builder_backing_bytes(retained, temporary, counts).unwrap_err();
            assert_eq!(error.to_string(), rejected().to_string());
        }
    }

    #[test]
    fn representation_retained_bytes_match_owned_backing() {
        let long = format!("0.{}1", "0".repeat(200));
        for family in ["qwen2", "qwen3", "llama"] {
            for layers in [1, 2, 10, 11] {
                for tied in [false, true] {
                    for epsilon in [json!("0.000001"), json!(&long), json!("1e-6"),
                        json!(1e-200), json!(1e200), json!(0.000001)] {
                        let mut document = family_source(family, layers);
                        document["tie_word_embeddings"] = json!(tied);
                        document["rms_norm_eps"] = epsilon;
                        let mut large = expansion();
                        large.max_layers = 16;
                        let mut roomy = limits();
                        roomy.max_operations_per_phase = 512;
                        let quote = ConfigLowererQuote::new(&document, workload(), large, roomy).unwrap();
                        let attempts = factory_attempts();
                        let retained = quote.representation_retained_bytes().unwrap().unwrap();
                        assert_eq!(factory_attempts(), attempts);
                        let plan = quote.construct().unwrap();
                        let actual = std::mem::size_of::<DecoderPlan>()
                            .checked_add(plan.checked_owned_backing_bytes(usize::MAX).unwrap()).unwrap();
                        assert!(retained >= actual, "{family}, layers={layers}, tied={tied}: {retained} < {actual}");
                    }
                }
            }
        }
    }

    #[test]
    fn representation_retained_bytes_support_and_factory_separation() {
        for family in ["qwen2", "qwen3", "llama"] {
            let mut document = family_source(family, 1);
            let mut quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            let attempts = factory_attempts();
            let retained = quote.representation_retained_bytes().unwrap();
            assert_eq!(factory_attempts(), attempts);
            assert!(retained.is_some());
            quote.representation = None;
            let attempts = factory_attempts();
            assert_eq!(quote.representation_retained_bytes().unwrap(), None);
            assert_eq!(factory_attempts(), attempts);
            for scaling in [json!({"rope_type":"linear", "factor":2.0}), json!(false), json!(0)] {
                document["rope_scaling"] = scaling;
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                assert_eq!(quote.representation_retained_bytes().unwrap(), None);
                assert_eq!(factory_attempts(), attempts);
            }
            document["rope_scaling"] = Value::Null;
            let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            let attempts = factory_attempts();
            assert_eq!(quote.representation_retained_bytes().unwrap(), retained);
            assert_eq!(factory_attempts(), attempts);
            document.as_object_mut().unwrap().remove("rms_norm_eps");
            let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            let attempts = factory_attempts();
            let missing = quote.representation_retained_bytes().unwrap();
            assert_eq!(factory_attempts(), attempts);
            assert_eq!(missing.is_some(), family == "llama");
            for invalid in [Value::Null, json!(true), json!([]), json!({})] {
                document["rms_norm_eps"] = invalid;
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                assert_eq!(quote.representation_retained_bytes().unwrap(), None);
                assert_eq!(factory_attempts(), attempts);
            }
            // Numeric validity remains the constructor's responsibility.
            for epsilon in [json!(0), json!(-1), json!("not a decimal")] {
                document["rms_norm_eps"] = epsilon;
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                let measured = quote.representation_retained_bytes().unwrap();
                assert_eq!(factory_attempts(), attempts);
                assert!(measured.is_some());
                assert!(quote.construct().is_err());
            }
        }
    }

    #[test]
    fn representation_retained_bytes_checked_overflow() {
        let zero = SourcePhaseRepresentationCounts {
            operations: 0, operation_dimension_slots: 0, input_references: 0,
            state_records: 0, state_dimension_slots: 0, attribute_nodes: 0,
            attribute_objects: 0, attribute_entries: 0, max_rank: 0,
        };
        let node = crate::owned_backing::checked_tree_node_bytes::<(String, Value)>().unwrap();
        for counts in [
            SourcePhaseRepresentationCounts { operations: usize::MAX, ..zero },
            SourcePhaseRepresentationCounts { input_references: usize::MAX, ..zero },
            SourcePhaseRepresentationCounts { state_records: usize::MAX, ..zero },
            SourcePhaseRepresentationCounts { operation_dimension_slots: usize::MAX, state_dimension_slots: 1, ..zero },
            SourcePhaseRepresentationCounts { operation_dimension_slots: usize::MAX, ..zero },
            SourcePhaseRepresentationCounts { attribute_entries: usize::MAX, attribute_objects: 1, ..zero },
            SourcePhaseRepresentationCounts { attribute_entries: usize::MAX, ..zero },
        ] {
            let error = representation_phase_retained_bytes(counts, 0, node).unwrap_err();
            assert_eq!(error.to_string(), rejected().to_string());
        }
        let error = representation_phase_retained_bytes(
            SourcePhaseRepresentationCounts { operations: 1, ..zero }, usize::MAX, node,
        ).unwrap_err();
        assert_eq!(error.to_string(), rejected().to_string());
    }

    #[test]
    fn representation_string_bounds_match_emitted_strings() {
        for family in ["qwen2", "qwen3", "llama"] {
            for layers in [1, 2, 10, 11] {
                for tied in [false, true] {
                    let mut document = family_source(family, layers);
                    document["tie_word_embeddings"] = json!(tied);
                    let mut large = expansion();
                    large.max_layers = 16;
                    let mut roomy = limits();
                    roomy.max_operations_per_phase = 512;
                    let quote = ConfigLowererQuote::new(&document, workload(), large, roomy).unwrap();
                    let attempts = factory_attempts();
                    let bounds = quote.representation_string_bounds().unwrap().unwrap();
                    let counts = quote.representation_counts().unwrap().unwrap();
                    assert_eq!(factory_attempts(), attempts);
                    let plan = quote.construct().unwrap();
                    assert_eq!(bounds.top_level_payload_bytes,
                        plan.schema_version.len() + plan.model_family.len() + plan.adapter.len()
                            + plan.config_digest.as_str().len());
                    for (phase, graph) in [&plan.prefill, &plan.decode].into_iter().enumerate() {
                        let actual = emitted_strings(graph);
                        assert_eq!(counts[phase], actual_representation(graph));
                        assert_eq!(actual.key_owners, counts[phase].attribute_entries);
                        assert_eq!(actual.key_bytes, bounds.attribute_key_bytes[phase]);
                        assert_eq!(actual.value_owners, bounds.attribute_value_string_owners[phase]);
                        assert_eq!(actual.identifier_owners, bounds.identifier_string_owners[phase]);
                        assert!(actual.value_bytes <= bounds.attribute_value_bytes[phase]);
                        assert!(actual.identifier_bytes + actual.key_bytes + actual.value_bytes
                            <= bounds.phase_payload_bytes[phase]);
                    }
                    let last = layers - 1;
                    let mut temporary = 35 * 64
                        + format!("model.layers.{last}.input_layernorm.weight").len()
                        + format!("model.layers.{last}.post_attention_layernorm.weight").len();
                    if family == "qwen3" {
                        temporary += format!("model.layers.{last}.self_attn.q_norm.weight").len()
                            + format!("model.layers.{last}.self_attn.k_norm.weight").len();
                    }
                    for stem in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                        "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"] {
                        temporary += format!("model.layers.{last}.{stem}").len()
                            + format!("model.layers.{last}.{stem}.weight").len();
                    }
                    if family == "qwen2" {
                        for stem in ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"] {
                            temporary += format!("model.layers.{last}.{stem}.bias").len();
                        }
                    }
                    assert_eq!(bounds.builder_temporary_payload_bytes, temporary);
                }
            }
        }
    }

    #[derive(Default)]
    struct EmittedStrings {
        key_owners: usize,
        key_bytes: usize,
        value_owners: usize,
        value_bytes: usize,
        identifier_owners: usize,
        identifier_bytes: usize,
    }

    fn emitted_strings(graph: &crate::DecoderGraph) -> EmittedStrings {
        fn attributes(value: &Value, result: &mut EmittedStrings) {
            match value {
                Value::Object(object) => {
                    for (key, value) in object {
                        result.key_owners += 1;
                        result.key_bytes += key.len();
                        attributes(value, result);
                    }
                }
                Value::Array(array) => {
                    for value in array {
                        attributes(value, result);
                    }
                }
                Value::String(value) => {
                    result.value_owners += 1;
                    result.value_bytes += value.len();
                }
                _ => {}
            }
        }
        let mut result = EmittedStrings::default();
        for operation in &graph.operations {
            result.identifier_owners += 1 + operation.inputs.len();
            result.identifier_bytes += operation.id.len()
                + operation.inputs.iter().map(String::len).sum::<usize>();
            attributes(&operation.attributes, &mut result);
        }
        for state in graph.state_inputs.iter().chain(&graph.state_outputs) {
            result.identifier_owners += 1;
            result.identifier_bytes += state.id.len();
        }
        result.identifier_owners += 1;
        result.identifier_bytes += graph.output.len();
        result
    }

    #[test]
    fn representation_string_bounds_epsilon_defaults_types_and_display() {
        let long = format!("0.{}1", "0".repeat(200));
        for family in ["qwen2", "qwen3", "llama"] {
            for epsilon in [json!("0.000001"), json!(&long), json!("1e-6"),
                json!(1e-200), json!(1e200), json!(0.000001), json!(1)] {
                let mut document = family_source(family, 1);
                document["rms_norm_eps"] = epsilon.clone();
                let oracle = match &epsilon {
                    Value::String(value) => value.clone(),
                    Value::Number(value) => {
                        // Same Number type decimal_string formats; allocating oracle
                        // is deliberately test-only, not a new numeric coercion.
                        assert_eq!(number_display_bytes(value).unwrap(), value.to_string().len());
                        value.to_string()
                    }
                    _ => unreachable!(),
                };
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                let bounds = quote.representation_string_bounds().unwrap().unwrap();
                assert_eq!(factory_attempts(), attempts);
                let plan = quote.construct().unwrap();
                for (phase, graph) in [&plan.prefill, &plan.decode].into_iter().enumerate() {
                    for operation in &graph.operations {
                        if let Some(epsilon) = operation.attributes.get("epsilon") {
                            assert_eq!(epsilon.as_str(), Some(oracle.as_str()));
                        }
                    }
                    let actual = emitted_strings(graph);
                    assert!(actual.value_bytes <= bounds.attribute_value_bytes[phase]);
                    assert_eq!(actual.value_owners, bounds.attribute_value_string_owners[phase]);
                }
            }
            let mut document = family_source(family, 1);
            document.as_object_mut().unwrap().remove("rms_norm_eps");
            let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            assert_eq!(quote.representation_string_bounds().unwrap().is_some(), family == "llama");
            if family == "llama" {
                let plan = quote.construct().unwrap();
                assert_eq!(plan.prefill.operations[1].attributes["epsilon"], json!("0.000001"));
            }
            for invalid in [Value::Null, json!(true), json!([]), json!({})] {
                document["rms_norm_eps"] = invalid;
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                assert_eq!(quote.representation_string_bounds().unwrap(), None);
                assert_eq!(factory_attempts(), attempts);
            }
        }
    }

    #[test]
    fn representation_string_bounds_recipe_not_source_bias_and_unsupported() {
        for family in ["qwen2", "qwen3", "llama"] {
            let mut document = family_source(family, 1);
            let baseline = ConfigLowererQuote::new(&document, workload(), expansion(), limits())
                .unwrap().representation_string_bounds().unwrap().unwrap();
            for bias in [false, true] {
                document["attention_bias"] = json!(bias);
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                let attempts = factory_attempts();
                assert_eq!(quote.representation_string_bounds().unwrap(), Some(baseline));
                assert_eq!(factory_attempts(), attempts);
            }
            document["rope_scaling"] = Value::Null;
            assert_eq!(ConfigLowererQuote::new(&document, workload(), expansion(), limits())
                .unwrap().representation_string_bounds().unwrap(), Some(baseline));
            for scaling in [json!({"rope_type":"linear", "factor":2.0}), json!(false), json!(0)] {
                document["rope_scaling"] = scaling;
                let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
                assert_eq!(quote.representation_string_bounds().unwrap(), None);
            }
            document.as_object_mut().unwrap().remove("rope_scaling");
            let mut quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            quote.representation = None;
            assert_eq!(quote.representation_string_bounds().unwrap(), None);
        }
    }

    #[test]
    fn representation_string_bounds_checked_arithmetic_and_layer_domain() {
        assert!(shared_dense_representation_string_bounds(0, false, true, 8, "qwen2", "pllm.qwen2.v1").is_err());
        for q in [false, true] {
            assert!(shared_dense_representation_string_bounds(1, q, true, usize::MAX, "x", "x").is_err());
        }
        assert!(string_byte_sum(&[usize::MAX, 1]).is_err());
        assert!(string_byte_product(usize::MAX, 2).is_err());
        let mut counter = StringByteCounter(usize::MAX);
        assert!(std::fmt::Write::write_str(&mut counter, "x").is_err());
        assert_eq!(counter.0, usize::MAX);
        let number = serde_json::Number::from(1);
        assert!(std::fmt::write(&mut counter, format_args!("{number}")).is_err());
        let mut document = source();
        document["num_hidden_layers"] = json!(u64::from(u32::MAX) + 1);
        // Test getter domain independently of existing factory-admission ceilings.
        let valid = source();
        let mut quote = ConfigLowererQuote::new(&valid, workload(), expansion(), limits()).unwrap();
        quote.document = &document;
        let attempts = factory_attempts();
        assert!(quote.representation_string_bounds().is_err());
        assert_eq!(factory_attempts(), attempts);
    }

    #[test]
    fn representation_string_bounds_measurement_not_numeric_acceptance() {
        for epsilon in [json!(0), json!(-1), json!("not a decimal")] {
            let mut document = source();
            document["rms_norm_eps"] = epsilon;
            let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            let attempts = factory_attempts();
            assert!(quote.representation_string_bounds().unwrap().is_some());
            assert_eq!(factory_attempts(), attempts);
            assert!(quote.construct().is_err());
        }
    }

    #[test]
    fn structural_counts_match_admitted_phase_graphs() {
        for (family, bias, tied) in [
            ("qwen2", false, true), ("qwen2", true, false),
            ("qwen3", false, false), ("llama", false, true),
        ] {
            let mut document = family_source(family, 2);
            document["attention_bias"] = json!(bias);
            document["tie_word_embeddings"] = json!(tied);
            let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
            let attempts = factory_attempts();
            let counts = quote.representation_counts().unwrap().unwrap();
            assert_eq!(factory_attempts(), attempts);
            let plan = quote.construct().unwrap();
            assert_eq!(counts, [actual_representation(&plan.prefill), actual_representation(&plan.decode)]);
            assert_eq!(counts[0].state_records, 4);
            assert_eq!(counts[1].state_records, 8);
        }
    }

    #[test]
    fn structural_counts_support_only_registered_unscaled_recipes() {
        for family in ["qwen2", "qwen3", "llama"] {
            let mut document = source();
            document["model_type"] = json!(family);
            document["head_dim"] = json!(2);
            let absent = ConfigLowererQuote::new(&document, workload(), expansion(), limits())
                .unwrap().representation_counts().unwrap();
            assert!(absent.is_some());
            document["rope_scaling"] = Value::Null;
            assert_eq!(ConfigLowererQuote::new(&document, workload(), expansion(), limits())
                .unwrap().representation_counts().unwrap(), absent);
            document["rope_scaling"] = json!({"rope_type":"linear", "factor":2.0});
            assert_eq!(ConfigLowererQuote::new(&document, workload(), expansion(), limits())
                .unwrap().representation_counts().unwrap(), None);
        }
        for family in ["unknown", "gpt2", "phi3", "gemma4", "qwen3_5"] {
            let mut document = source();
            document["model_type"] = json!(family);
            assert!(ConfigLowererQuote::new(&document, workload(), expansion(), limits()).is_err());
        }
    }

    #[test]
    fn structural_count_arithmetic_rejects_overflow() {
        for qk_norm in [false, true] {
            assert!(shared_dense_representation_counts(usize::MAX, qk_norm).is_err());
            // Operations fit while dimension/attribute cardinalities overflow.
            assert!(shared_dense_representation_counts(usize::MAX / 98 + 1, qk_norm).is_err());
        }
    }

    #[test]
    fn actual_factory_matches_independent_original_byte_lowerer() {
        let document = source();
        let original = crate::lower_model_json_with_budget(
            &serde_json::to_vec(&document).unwrap(),
            workload(),
            expansion(),
        )
        .unwrap();
        let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
        let admitted = quote.construct().unwrap();
        assert_eq!(admitted, original);
        assert_eq!(admitted.digest(), original.digest());
    }

    #[test]
    fn exact_layout_cap_and_one_short_before_factory() {
        let document = source();
        let quote = ConfigLowererQuote::new(&document, workload(), expansion(), limits()).unwrap();
        let bytes = quote.factory_bytes();
        let mut exact = limits();
        exact.max_factory_bytes = bytes;
        let exact_quote =
            ConfigLowererQuote::new(&document, workload(), expansion(), exact).unwrap();
        assert_eq!(exact_quote.factory_bytes(), bytes);
        let mut short = exact;
        short.max_factory_bytes -= 1;
        assert!(ConfigLowererQuote::new(&document, workload(), expansion(), short).is_err());
        let plan = exact_quote.construct().unwrap();
        assert!(plan.checked_owned_backing_bytes(bytes).unwrap() <= bytes);
    }

    #[test]
    fn genuine_dimensions_reject_before_semantic_factory() {
        let mut document = source();
        document["hidden_size"] = json!(1024);
        // The ordinary semantic factory has no caller width allowance; refuse
        // the actual opt-in dimensional limit before invoking that factory.
        assert!(ConfigLowererQuote::new(&document, workload(), expansion(), limits()).is_err());
    }
}
