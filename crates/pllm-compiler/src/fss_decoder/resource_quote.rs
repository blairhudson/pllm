//! Arithmetic for public resource records, preparation and cache bootstrap facts.
//! Bootstrap admits only an initial floor, not complete construction/peak cost.
//! Preparation borrows existing owners; schedule phases borrow live counters.
//! No second ledger or Plan builder; constructor admission is not full execution
//! work/material admission and does not enlarge the native geometry envelope.
//! Wavefront preadmission covers backing and retained Lookup chunk metadata;
//! virtual traversal work remains later. The additive tariff can refuse former fits.
//! Logical accounting only, not physical-memory or full-capacity authority.
use super::{AdmissionContext, AdmissionFailure, AdmissionGate, AdmissionStage, Capacity, Error, Limits, Resources};
use super::program::Code;
use pllm_garble::fusefss_backend::composition::{self, cache, wavefront};
use pllm_garble::fusefss_backend::wire::ImportGuard;
use pllm_models::DecoderPlan;

// Twelve known entrypoint schedule births, for the native Resources cumulative
// tariff only: dealer and each worker admit quote + Scan, then execute quote +
// Dealer/Role. The prefix quote Schedule drops before driver construction;
// this is not the unchanged three-live-schedule storage/peak allowance.
// Preflight, extra admissions, setup/tail/cleanup and OriginalSourceWork
// prepayment remain unfunded/unclosed. Compiler Resources.work is not an actual
// OriginalSourceWork debit; this tariff makes no such funding claim.
const WAVE_ENTRYPOINT_SCHEDULE_BIRTHS: usize = 12;

fn add(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_add(b).ok_or(Error::Resource)
}
fn mul(a: usize, b: usize) -> Result<usize, Error> {
    a.checked_mul(b).ok_or(Error::Resource)
}
fn array_bytes<T>(capacity: usize) -> Result<usize, Error> {
    pllm_models::owned_backing::checked_array_bytes::<T>(capacity).map_err(|_| Error::Resource)
}

/// Description-only packet and frame census for successfully priced kernels.
/// Both holders have the same public packet bounds and frame geometry.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FloorTransportQuote {
    pub linear_floor_lanes: usize,
    pub fresh_material_bytes_both_holders: usize,
    pub fresh_material_bytes_by_operator: OperatorCounts,
    pub encoded_dcf_bytes_by_operator: OperatorCounts,
    pub encoded_dcf_bytes_both_holders: usize,
    pub triple_bytes_both_holders: usize,
    pub triple_bytes_by_operator: OperatorCounts,
    pub mask_and_auxiliary_bytes_both_holders: usize,
    /// Each party has one share per triple pair. Do not sum across parties.
    pub triple_pairs: usize,
    pub records_per_holder: usize,
    pub packet_bytes_per_holder_bound: usize,
    pub largest_packet_bytes_bound: usize,
    pub peer_frames_per_holder: usize,
    pub peer_frame_bytes_both_holders: usize,
    pub peer_frame_bytes_by_operator: OperatorCounts,
    pub peer_frames_by_operator: OperatorCounts,
}

/// Resources attributed to the dispatching instruction, including its checks.
/// Fixed-size even when the descriptive walk stops partway through a kernel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct OperatorCounts {
    pub embedding: usize,
    pub linear: usize,
    pub norm: usize,
    pub product: usize,
    pub activation: usize,
    pub rotary: usize,
    pub scores: usize,
    pub scale: usize,
    pub softmax: usize,
    pub values: usize,
    pub argmax: usize,
    pub validity_mask: usize,
    pub other: usize,
}

impl OperatorCounts {
    fn charge(&mut self, code: Option<Code>, amount: usize) -> Result<(), Error> {
        use Code::*;
        let counter = match code {
            Some(Embedding { .. }) => &mut self.embedding,
            Some(Linear { .. }) => &mut self.linear,
            Some(Norm { .. }) => &mut self.norm,
            Some(Product(..)) => &mut self.product,
            Some(Activation { .. }) => &mut self.activation,
            Some(Rotary { .. }) => &mut self.rotary,
            Some(Scores { .. }) => &mut self.scores,
            Some(Scale { .. }) => &mut self.scale,
            Some(Softmax(_)) => &mut self.softmax,
            Some(Values { .. }) => &mut self.values,
            Some(Argmax(_)) => &mut self.argmax,
            None => &mut self.validity_mask,
            Some(Add(..) | Slice { .. } | Heads { .. } | Identity(_) | Mask(_) | Last(_)) => &mut self.other,
        };
        *counter = add(*counter, amount)?;
        Ok(())
    }
}

impl FloorTransportQuote {
    pub(super) fn kernel(
        &mut self, plan: &composition::Plan<'_>, wave: Option<wavefront::Resources>, code: Option<Code>,
    ) -> Result<(), Error> {
        let resources = plan.resources();
        let mut next = *self;
        let mut keys = 0;
        for pc in plan.material_steps() {
            let (transport, encoded) = plan.step_transport_and_key_bytes(pc)?;
            keys = add(keys, mul(2, encoded)?)?;
            let packet = transport.packet_bytes_bound;
            next.records_per_holder = add(next.records_per_holder, 1)?;
            next.packet_bytes_per_holder_bound = add(next.packet_bytes_per_holder_bound, packet)?;
            next.largest_packet_bytes_bound = next.largest_packet_bytes_bound.max(packet);
        }
        if next.records_per_holder - self.records_per_holder != resources.secret_steps {
            return Err(Error::Context);
        }
        let frames = wave.map_or(resources.frames_per_party, |w| w.rounds);
        next.peer_frames_per_holder = add(next.peer_frames_per_holder, frames)?;
        next.peer_frames_by_operator.charge(code, frames)?;
        let frame_bytes = match wave {
            Some(w) => mul(2, w.frame_bytes_per_party)?,
            None => resources.frame_bytes_total,
        };
        next.peer_frame_bytes_both_holders = add(next.peer_frame_bytes_both_holders, frame_bytes)?;
        next.peer_frame_bytes_by_operator.charge(code, frame_bytes)?;
        next.fresh_material_bytes_both_holders = add(next.fresh_material_bytes_both_holders,
            resources.private_material_bytes_total)?;
        next.fresh_material_bytes_by_operator.charge(code, resources.private_material_bytes_total)?;
        let triples = mul(resources.triples_per_party, composition::Plan::TRIPLE_PAIR_BYTES)?;
        let residual = resources.private_material_bytes_total.checked_sub(add(keys, triples)?)
            .ok_or(Error::Context)?;
        next.encoded_dcf_bytes_by_operator.charge(code, keys)?;
        next.encoded_dcf_bytes_both_holders = add(next.encoded_dcf_bytes_both_holders, keys)?;
        next.triple_bytes_both_holders = add(next.triple_bytes_both_holders, triples)?;
        next.triple_bytes_by_operator.charge(code, triples)?;
        next.mask_and_auxiliary_bytes_both_holders = add(next.mask_and_auxiliary_bytes_both_holders, residual)?;
        next.triple_pairs = add(next.triple_pairs, resources.triples_per_party)?;
        *self = next;
        Ok(())
    }

    pub fn replay_guard_disk_bytes_per_holder(self, capacity: Capacity) -> Result<u64, Error> {
        let records = self.records_per_holder.max(1);
        if capacity == Capacity::Decoder {
            Ok(ImportGuard::indexed_file_resources(records)?.disk_bytes)
        } else {
            ImportGuard::indexed_reservation_bytes(records)?;
            Ok(0)
        }
    }
}

pub(super) struct Quote<'a> {
    resources: &'a mut Resources,
    limits: Limits,
    capacity: Capacity,
    native: composition::Resources,
    wave: Option<wavefront::Resources>,
    inputs: usize,
    cached: bool,
}

impl<'a> Quote<'a> {
    // Debit the known-entrypoint schedule backing tariff on the live compiler
    // counters before construction. Native Plan custody continues to fund bytes.
    // Failure is spent work, not a refundable credit or a second ledger.
    pub(super) fn wave_backing(
        resources: &mut Resources, limits: Limits, plan: &composition::Plan<'_>,
    ) -> Result<usize, Error> {
        let backing = wavefront::Schedule::backing_resources(plan)?;
        resources.work = add(resources.work, mul(backing.construction_work, WAVE_ENTRYPOINT_SCHEDULE_BIRTHS)?)?;
        resources.public_copy_bytes = add(resources.public_copy_bytes,
            mul(backing.metadata_bytes, WAVE_ENTRYPOINT_SCHEDULE_BIRTHS)?)?;
        if resources.work > limits.max_work
            || resources.public_copy_bytes > limits.max_public_copy_bytes
        {
            return Err(Error::Resource);
        }
        // Preserve the original prefix and its cap refusal precedence above.
        // Each successful constructor calls resources twice per stored Lookup:
        // V = 2S chunk visits, at 64 logical metadata units per visit, Q = 128S.
        // Price the twelve known entrypoint births: delta = 12Q = 1536S.
        // S is stored chunks, not tensor virtual lanes. This is a partial
        // cumulative tariff repair only, with the unfunded scope above, not
        // a CPU/time/physical bound or a conversion of NativeCost DCF-bit work.
        // Primitive internals and predicate/GELU remain held; virtual traversal
        // residual is priced separately below.
        // Accepted totals increase: this delta is deliberately not ledger-neutral.
        Self::wave_lookup_metadata(resources, limits, plan.stored_lookup_chunks())?;
        Ok(backing.construction_work)
    }

    fn wave_lookup_metadata(
        resources: &mut Resources, limits: Limits, stored_chunks: usize,
    ) -> Result<(), Error> {
        let per_constructor = mul(stored_chunks, 128)?;
        let delta = mul(per_constructor, WAVE_ENTRYPOINT_SCHEDULE_BIRTHS)?;
        resources.work = add(resources.work, delta)?;
        if resources.work > limits.max_work {
            return Err(Error::Resource);
        }
        Ok(())
    }

    // Borrowed census only: no serialization, digest, graph validation, or owner
    // construction may precede native construction admission.
    pub(super) fn plan_owned(plan: &DecoderPlan) -> Result<usize, Error> {
        fn json(value: &serde_json::Value, depth: usize) -> Result<usize, Error> {
            if depth > 16 { return Err(Error::Resource); }
            match value {
                serde_json::Value::String(s) => Ok(s.capacity()),
                serde_json::Value::Array(a) => a.iter().try_fold(
                    array_bytes::<serde_json::Value>(a.capacity())?,
                    |n, v| add(n, json(v, depth + 1)?)),
                serde_json::Value::Object(m) => m.iter().try_fold(mul(m.len(), 1024)?,
                    |n, (k, v)| add(add(n, k.capacity())?, json(v, depth + 1)?)),
                _ => Ok(0),
            }
        }
        // Inline fields (including both graph headers and digest/Vec handles)
        // already live in DecoderPlan. Charge only their heap backing below.
        let mut bytes = add(std::mem::size_of::<DecoderPlan>(), plan.config_digest.backing_capacity_bytes())?;
        for s in [&plan.schema_version, &plan.model_family, &plan.adapter] {
            bytes = add(bytes, s.capacity())?;
        }
        // Empty is semantically supported, but its retained capacity still owns
        // memory. Native rejects nonempty methods before this census; SDK callers
        // of the shared census must also account for each populated method.
        bytes = add(bytes, array_bytes::<pllm_models::AppliedMethod>(plan.transformations.capacity())?)?;
        for method in &plan.transformations {
            for s in [&method.component, &method.implementation, &method.method_id] {
                bytes = add(bytes, s.capacity())?;
            }
            bytes = add(add(bytes, method.input_digest.backing_capacity_bytes())?,
                method.configuration_digest.backing_capacity_bytes())?;
        }
        for g in [&plan.prefill, &plan.decode] {
            bytes = add(add(bytes, g.output.capacity())?,
                array_bytes::<pllm_models::ModelOperation>(g.operations.capacity())?)?;
            for states in [&g.state_inputs, &g.state_outputs] {
                bytes = add(bytes, array_bytes::<pllm_models::StateTensor>(states.capacity())?)?;
                for state in states {
                    bytes = add(add(bytes, state.id.capacity())?, array_bytes::<u64>(state.shape.capacity())?)?;
                }
            }
            for op in &g.operations {
                bytes = add(add(add(bytes, op.id.capacity())?,
                    array_bytes::<String>(op.inputs.capacity())?)?,
                    array_bytes::<u64>(op.output_shape.capacity())?)?;
                for input in &op.inputs { bytes = add(bytes, input.capacity())?; }
                bytes = add(bytes, json(&op.attributes, 0)?)?;
            }
        }
        Ok(bytes)
    }

    pub(super) fn compile_external(plan_bytes: usize) -> Result<usize, Error> {
        let bindings = mul(2, std::mem::size_of::<super::sdk::SourceExecutionBinding>())?;
        // Pending -> imported ownership moves, but both enclosing layouts and
        // two descriptor copies may overlap during source construction. The
        // resolved owner remains external, with its canonical composition live.
        // Includes legacy None layout growth; never hides it in old slack.
        let headers = add(super::import::owner_header_bytes()?, std::mem::size_of::<crate::ResolvedExperimentComposition>())?;
        let descriptors = mul(2, Self::resolved_descriptor()?)?;
        // Canonical Vec growth bound, the separately retained model string,
        // and two fixed-length Digest String owners in the opaque resolver.
        let canonical = add(mul(2, super::sdk::MAX_EXPERIMENT_BYTES)?, 1024 + 2 * 64)?;
        add(plan_bytes, add(add(add(add(4096, bindings)?, headers)?, descriptors)?, canonical)?)
    }

    /// Historical scalar estimate, NOT a complete representation-backed peak
    /// price or preparse protection. Generic resolution does not call it.
    /// The old 27/85 entry assumptions are not an independently verified census
    /// of every serialized optional field. Python/native allocation growth and
    /// overlap remain unpriced here. Retained owner quotes below stay separate.
    pub(super) fn resolution_bound(bytes: usize) -> Result<usize, Error> {
        if bytes == 0 || bytes > super::sdk::MAX_EXPERIMENT_BYTES { return Err(Error::Resource); }
        let fixed = add(std::mem::size_of::<crate::ExperimentDocument>(),
            std::mem::size_of::<[(&str, &str, super::sdk::SelectedKernel); 20]>())?;
        let bound = add(add(add(add(mul(bytes, 10)?, mul(27 + 85, 1024)?)?, fixed)?,
            std::mem::size_of::<crate::ResolvedExperimentComposition>())?, mul(2, Self::resolved_descriptor()?)?)?;
        if bound > pllm_garble::fusefss_backend::MAX_ALLOCATION_BYTES { return Err(Error::Resource); }
        Ok(bound)
    }

    pub(super) fn resolved_descriptor() -> Result<usize, Error> {
        let bytes = add(std::mem::size_of::<super::sdk::ResolvedAdmission>(), 3 * 1024)?;
        if bytes > pllm_garble::fusefss_backend::MAX_ALLOCATION_BYTES { return Err(Error::Resource); }
        Ok(bytes)
    }

    // SDK reporting uses its conservative source bound; native recomputes from
    // its custodied Source. Neither this estimate nor SourcePhaseAdmission is a
    // caller-supplied admission token. Keep the existing preparation weights.
    pub(super) fn preparation_peak(
        plan: &DecoderPlan, source_bytes: usize, proofs: bool,
    ) -> Result<usize, Error> {
        let owned = Self::plan_owned(plan)?;
        let nodes = mul(plan.prefill.operations.len(),
            std::mem::size_of::<super::program::Node>() + 4 * 8)?;
        let energy = if proofs { super::energy::reservation_bound(plan.prefill.operations.len())? } else { 0 };
        let scratch = add(add(mul(super::MAX_NODES, 512)?, mul(super::sdk::MAX_CONFIG_BYTES, 3)?)?,
            super::sdk::MAX_CONTRACT_BYTES)?;
        let external_scratch = Self::compile_external(owned)?.checked_sub(owned).ok_or(Error::Resource)?;
        let base = add(add(add(add(add(add(mul(owned, 3)?, source_bytes)?, nodes)?, energy)?, scratch)?, external_scratch)?,
            std::mem::size_of::<super::Program>())?;
        add(base, if proofs { pllm_garble::fusefss_backend::MAX_ALLOCATION_BYTES / 3 } else { 0 })
    }

    pub(super) fn construction_limit(
        plan: &DecoderPlan, source: &super::Source, meta_nodes: usize, meta_bytes: usize,
    ) -> Result<usize, Error> {
        let proofs = source.capacity() == Capacity::Decoder || source.checked_ranges();
        let cap = pllm_garble::fusefss_backend::MAX_ALLOCATION_BYTES;
        if Self::preparation_peak(plan, source.reservation_bytes(), proofs)? > cap {
            return Err(Error::Resource);
        }
        // Preserve the old three compiler owners / three gate Budgets formula.
        // Prospective energy reservation equals Ledger::resident_bytes after new.
        let energy = if proofs { super::energy::reservation_bound(plan.prefill.operations.len())? } else { 0 };
        let nodes = mul(plan.prefill.operations.len(),
            std::mem::size_of::<super::program::Node>() + 2 * std::mem::size_of::<Vec<usize>>() + 10 * 8)?;
        let metadata = add(add(add(add(add(source.reservation_bytes(), std::mem::size_of::<super::Program>())?, energy)?, nodes)?,
            add(mul(meta_nodes, 128)?, mul(meta_bytes, 2)?)?)?,
            mul(add(plan.prefill.operations.len(), plan.decode.operations.len())?, 4096)?)?;
        let remainder = cap.checked_sub(mul(metadata, 3)?).ok_or(Error::Resource)? / 3;
        if proofs {
            let descriptor = cache::SourceTableCache::bootstrap_descriptor(source.digest(), cache::Limits {
                max_entries: cache::MAX_ENTRIES,
                max_retained_bytes: cache::MAX_RETAINED_BYTES,
            })?;
            if remainder == 0 || descriptor.metadata_reservation_bytes > remainder {
                return Err(Error::Resource);
            }
        }
        Ok(if proofs { remainder } else { 0 })
    }

    pub(super) fn compiler_reservation(metadata: usize, live: usize) -> Result<usize, Error> {
        add(mul(metadata, 3)?, mul(live, 2)?)
    }

    // Borrow actual validated Program geometry and its last-use peak. This is
    // only the existing per-party live-owner tariff, not cumulative admission.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn live_array_reservation(
        peak: usize, sequence: usize, selections: usize, vocabulary: usize,
        batch_rows: usize, nodes: usize, capacity: Capacity, wavefront: bool,
    ) -> Result<usize, Error> {
        let output = mul(mul(8, super::MAX_VALUES)?, 8)?;
        let gather = if capacity == Capacity::Decoder {
            // Complete compact one-hot batch plus the two shared-reader buffers;
            // produced kernel/import owners remain in the native reservation.
            output.max(add(mul(mul(batch_rows, vocabulary)?, 8)?,
                mul(2, super::capacity::SOURCE_READ_BYTES)?)?)
        } else {
            output
        };
        let backing = mul(nodes,
            std::mem::size_of::<Option<zeroize::Zeroizing<Vec<u64>>>>())?;
        let live = add(add(add(peak, mul(8, add(sequence, selections)?)?)?, gather)?, backing)?;
        if wavefront {
            // Full tournament frontier and bounded lane-major gather/output.
            add(live, add(mul(8, add(vocabulary, 1)?)?,
                mul(mul(2, 8)?, composition::MAX_INPUTS)?)?)
        } else {
            Ok(live)
        }
    }

    pub(super) fn available_per_role(metadata: usize, live: usize) -> Result<usize, Error> {
        let compiler = Self::compiler_reservation(metadata, live)?;
        let available = pllm_garble::fusefss_backend::MAX_ALLOCATION_BYTES
            .checked_sub(compiler).filter(|&n| n > 0).ok_or(Error::Resource)?;
        let per_role = available / 3;
        if per_role == 0 { return Err(Error::Resource); }
        Ok(per_role)
    }

    // All inputs are already retained scalars or allocation-free cache facts.
    // The closure is the private construction boundary: refusal never calls it.
    pub(super) fn bootstrap<T>(
        metadata: usize,
        live: usize,
        source_reservation: usize,
        descriptor: cache::BootstrapDescriptor,
        limits: Limits,
        factory: impl FnOnce(Resources) -> Result<T, Error>,
    ) -> Result<T, Error> {
        let cache = descriptor.metadata_reservation_bytes;
        let work = add(add(mul(metadata, 3)?, mul(cache, 3)?)?,
            mul(descriptor.numeric_revision_hash_bytes, 3)?)?;
        let copies = mul(source_reservation, 3)?;
        let compiler = Self::compiler_reservation(metadata, live)?;
        let floor = add(compiler, mul(cache, 3)?)?;
        let per_role = Self::available_per_role(metadata, live)?;
        if work > limits.max_work || copies > limits.max_public_copy_bytes
            || floor > pllm_garble::fusefss_backend::MAX_ALLOCATION_BYTES
            || cache > per_role
        {
            return Err(Error::Resource);
        }
        factory(Resources {
            work,
            metadata_bytes: metadata,
            live_array_bytes_per_party: live,
            source_table_cache_bytes_per_role: cache,
            public_copy_bytes: copies,
            // A bootstrap floor is deliberately not the full native peak.
            ..Resources::default()
        })
    }

    // Mutations and early copy-limit checks deliberately precede runtime's
    // cache-delta validation, just as before extraction. Failure is not rollback.
    pub(super) fn begin(
        resources: &'a mut Resources,
        limits: Limits,
        capacity: Capacity,
        native: composition::Resources,
        wave: Option<(wavefront::Resources, usize)>,
        inputs: usize,
        cached: bool,
    ) -> Result<Self, Error> {
        let mut quote = Self { resources, limits, capacity, native,
            wave: wave.map(|(wave, _)| wave), inputs, cached };
        let r = &mut *quote.resources;
        r.kernels = add(r.kernels, 1)?;
        r.primitive_requests_per_party = add(r.primitive_requests_per_party, native.secret_steps)?;
        r.work = add(r.work, mul(native.cumulative_work, 2)?)?;
        if native.template_copy_bytes != 0 {
            let copies = mul(native.template_copy_bytes, 3)?;
            quote.public_copy(copies)?;
            quote.resources.work = add(quote.resources.work, copies)?;
        }
        if let Some((wave, backing_work)) = wave {
            // Only the residual is new: tensor virtual traversal/group/hash
            // work charges logical instructions. Backing copies were spent
            // before construction under the twelve-known-entrypoint tariff.
            // The additive chunk tariff is separate: NEVER subtract it here.
            let residual = wave.construction_work.checked_sub(backing_work)
                .ok_or(Error::Resource)?;
            quote.resources.work = add(quote.resources.work, mul(residual, WAVE_ENTRYPOINT_SCHEDULE_BIRTHS)?)?;
        }
        Ok(quote)
    }

    fn public_copy(&mut self, bytes: usize) -> Result<(), Error> {
        self.resources.public_copy_bytes = add(self.resources.public_copy_bytes, bytes)?;
        if self.resources.public_copy_bytes > self.limits.max_public_copy_bytes {
            return Err(Error::Resource);
        }
        Ok(())
    }

    // Deltas are validated by runtime against its accounted_tables snapshot.
    // lowered_metadata is already multiplied by three there, before the cache
    // context checks; preserve that validation/error ordering and do not reprice.
    pub(super) fn tables(
        &mut self,
        tables: cache::Stats,
        references: usize,
        misses: usize,
        retained: usize,
        copied: usize,
        lowered_metadata: usize,
    ) -> Result<(), Error> {
        let r = self.native;
        let table_lowering = if self.cached {
            let chunks = r.public_table_reservation_bytes.div_ceil(256 * 8);
            let per_reference = add(4096, mul(tables.retained_entries, 64)?)?;
            add(add(mul(retained, 48)?, mul(mul(references, per_reference)?, 3)?)?,
                mul(chunks, 192)?)?
        } else {
            mul(r.public_table_reservation_bytes, 48)?
        };
        let lowering = add(add(add(table_lowering, mul(self.inputs, 32)?)?,
            mul(r.instructions, 4)?)?, 1024)?;
        self.resources.work = add(self.resources.work, lowering)?;
        self.resources.work = add(self.resources.work, lowered_metadata)?;
        // Miss allowance covers raw identity metadata only. Chunk construction
        // metadata, payload copies, and each statistics commitment remain priced.
        let metadata_copies = add(add(add(mul(references, 24)?, mul(misses, 512)?)?,
            lowered_metadata)?, mul(3, std::mem::size_of::<cache::Stats>())?)?;
        self.resources.public_copy_bytes = add(self.resources.public_copy_bytes,
            add(mul(copied, 3)?, metadata_copies)?)?;
        Ok(())
    }

    // Runtime hashes table counters and advances accounted_tables BEFORE this
    // phase, and hashes selection/node/Plan only AFTER this phase succeeds.
    pub(super) fn finish(self, tables: cache::Stats) -> Result<(), Error> {
        self.finish_context(tables).map_err(|failure| failure.error)
    }

    pub(super) fn finish_context(self, tables: cache::Stats) -> Result<(), AdmissionFailure<Error>> {
        self.finish_body(tables, None, None).map_err(|failure| failure.with_context_if_absent(
            AdmissionContext::new(AdmissionStage::ResourceQuote, AdmissionGate::ResourceAccounting)))
    }

    // Observation is not admission: cumulative private material and opt-in peer-
    // frame demand may be exceeded; all other same-kernel gates remain hard.
    pub(super) fn finish_observing(
        self, tables: cache::Stats, first_material: &mut Option<AdmissionContext>,
    ) -> Result<(), AdmissionFailure<Error>> {
        self.finish_observing_options(tables, first_material, None)
    }

    pub(super) fn finish_observing_options(
        self, tables: cache::Stats, first_material: &mut Option<AdmissionContext>,
        first_frame: Option<&mut Option<AdmissionContext>>,
    ) -> Result<(), AdmissionFailure<Error>> {
        self.finish_body(tables, Some(first_material), first_frame).map_err(|failure| failure.with_context_if_absent(
            AdmissionContext::new(AdmissionStage::ResourceQuote, AdmissionGate::ResourceAccounting)))
    }

    fn finish_body(self, tables: cache::Stats, mut observed: Option<&mut Option<AdmissionContext>>,
        mut observed_frames: Option<&mut Option<AdmissionContext>>) -> Result<(), AdmissionFailure<Error>> {
        let r = self.native;
        let resources = self.resources;
        resources.source_table_cache_bytes_per_role =
            add(tables.retained_bytes, tables.metadata_reservation_bytes)?;
        resources.material_bytes = add(resources.material_bytes, r.private_material_bytes_total)?;
        let frames = match self.wave {
            Some(wave) => mul(2, wave.frame_bytes_per_party)?,
            None => r.frame_bytes_total,
        };
        resources.frame_bytes = add(resources.frame_bytes, frames)?;
        // Cached handle writes occur at issuance AND receiving-role import.
        resources.public_copy_bytes = add(resources.public_copy_bytes,
            mul(r.public_table_copy_bytes_total, if self.cached { 2 } else { 1 })?)?;
        // Independent worker Plans and dealer Plan: combined already contains
        // one Plan, both registers, paired issuance and retained frame overlap.
        let wave_extra = self.wave.map_or(0, |w| w.additional_reservation_bytes);
        let native = add(add(r.combined_reservation_bytes, wave_extra)?,
            mul(r.plan_reservation_bytes, 2)?)?;
        let native = add(native.max(mul(3, r.template_construction_bytes)?),
            mul(add(tables.retained_bytes, tables.metadata_reservation_bytes)?, 3)?)?;
        resources.peak_native_bytes = resources.peak_native_bytes.max(native);
        // Full request cache PLUS referenced Plan table reservations: no sharing
        // discount; miss-time generated-value/Table overlap remains covered.
        resources.combined_reservation_bytes = add(
            add(mul(3, resources.metadata_bytes)?, mul(2, resources.live_array_bytes_per_party)?)?,
            resources.peak_native_bytes,
        )?;
        let l = self.limits;
        let kernel_limit = match self.capacity {
            Capacity::Capsule => 32768,
            Capacity::Decoder => 1 << 22,
        };
        // Same short-circuit comparison order, after the same counter mutations.
        let rejected = if resources.kernels > kernel_limit {
            Some((AdmissionGate::Kernels, resources.kernels, kernel_limit))
        } else if resources.work > l.max_work {
            Some((AdmissionGate::Work, resources.work, l.max_work))
        } else if resources.material_bytes > l.max_material_bytes && observed.is_none() {
            Some((AdmissionGate::MaterialBytes, resources.material_bytes, l.max_material_bytes))
        } else {
            if resources.material_bytes > l.max_material_bytes {
                if let Some(first) = observed.as_mut() {
                    if first.is_none() {
                        let mut context = AdmissionContext::new(AdmissionStage::ResourceQuote, AdmissionGate::MaterialBytes);
                        context.required = Some(resources.material_bytes);
                        context.limit = Some(l.max_material_bytes);
                        **first = Some(context);
                    }
                }
            }
            if resources.frame_bytes > l.max_frame_bytes && observed_frames.is_none() {
                Some((AdmissionGate::FrameBytes, resources.frame_bytes, l.max_frame_bytes))
            } else {
                if resources.frame_bytes > l.max_frame_bytes {
                    if let Some(first) = observed_frames.as_mut() {
                        if first.is_none() {
                            let mut context = AdmissionContext::new(AdmissionStage::ResourceQuote, AdmissionGate::FrameBytes);
                            context.required = Some(resources.frame_bytes);
                            context.limit = Some(l.max_frame_bytes);
                            **first = Some(context);
                        }
                    }
                }
                if resources.public_copy_bytes > l.max_public_copy_bytes {
                    Some((AdmissionGate::PublicCopyBytes, resources.public_copy_bytes, l.max_public_copy_bytes))
                } else if resources.combined_reservation_bytes > pllm_garble::fusefss_backend::MAX_ALLOCATION_BYTES {
                    Some((AdmissionGate::NativeBytes, resources.combined_reservation_bytes,
                        pllm_garble::fusefss_backend::MAX_ALLOCATION_BYTES))
                } else {
                    None
                }
            }
        };
        if let Some((gate, required, limit)) = rejected {
            let mut context = AdmissionContext::new(AdmissionStage::ResourceQuote, gate);
            context.required = Some(required);
            context.limit = Some(limit);
            return Err(AdmissionFailure::from(Error::Resource).with_context_if_absent(context));
        }
        Ok(())
    }
}

#[cfg(test)]
mod lookup_metadata_tests {
    use super::*;

    #[test]
    fn checked_tariff_overflow_preserves_committed_original_prefix() {
        // Private arithmetic controls only; production census always comes from
        // the original Plan. No caller setter or replacement ledger is exposed.
        let prefix = 37;
        for chunks in [usize::MAX / 128 + 1, usize::MAX / 1536 + 1] {
            let mut resources = Resources { work: prefix, ..Resources::default() };
            assert_eq!(Quote::wave_lookup_metadata(&mut resources, Limits::default(), chunks),
                Err(Error::Resource));
            assert_eq!(resources.work, prefix);
        }
        let mut resources = Resources { work: usize::MAX - 1535, ..Resources::default() };
        assert_eq!(Quote::wave_lookup_metadata(&mut resources, Limits::default(), 1),
            Err(Error::Resource));
        assert_eq!(resources.work, usize::MAX - 1535);
        let mut resources = Resources { work: usize::MAX - 1536, ..Resources::default() };
        assert_eq!(Quote::wave_lookup_metadata(&mut resources,
            Limits { max_work: usize::MAX, ..Limits::default() }, 1), Ok(()));
        assert_eq!(resources.work, usize::MAX);
    }
}
