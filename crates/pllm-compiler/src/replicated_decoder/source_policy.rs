//! Server-only resource permission. Not source/configuration authentication.
//! The server adapter supplies its authenticated Experiment and admitted config;
//! no Manifest field is a policy input. Original source issuance stays unchanged.
use super::{Error, ExecutionPolicy, RangePolicy, WeightMode};
#[cfg(test)]
use crate::ExperimentDocument;
use crate::{original_source, plan_input::json};
use pllm_garble::shared_allocation::{OwnedCharged, MAX_ALLOCATION_BYTES};
use pllm_models::{ConfigLowererLimits, DecoderExpansionBudget, DecoderWorkload};

#[path = "experiment_observation.rs"]
mod experiment_observation;

#[path = "source_policy_capacity.rs"]
mod capacity;
pub(in crate::replicated_decoder) use capacity::{
    POLICY_ENDPOINT_BYTES, POLICY_CONTROL_BYTES, POLICY_NOMINAL_MAX,
};

pub(super) const CONFIG_BYTES: usize = original_source::BOOTSTRAP_CONFIG_BYTES;
pub(super) const PUBLIC_ELEMENTS: u64 = 1 << 29;
pub(super) const ORDINARY_LANES: usize = 1 << 20;
pub(super) const DESCRIPTORS: usize = crate::original_import::DESCRIPTORS;
pub(super) const SOURCE_WORK: u64 = original_source::BOOTSTRAP_SOURCE_WORK;

// Passive test evidence only: no projected facts or duplicate policy checks.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PolicyRefusal {
    Descriptor,
    ServerActivation,
    ManifestBinding,
    InputBudget,
    OutputBudget,
}

#[cfg(test)]
std::thread_local! {
    // None disables recording; Some(None) arms one scoped first-refusal slot.
    static POLICY_REFUSAL: std::cell::Cell<Option<Option<PolicyRefusal>>> = const {
        std::cell::Cell::new(None)
    };
}

#[cfg(test)]
fn record_policy_refusal(site: PolicyRefusal) {
    POLICY_REFUSAL.with(|slot| {
        if slot.get() == Some(None) {
            slot.set(Some(Some(site)));
        }
    });
}

// The non-test expansion is exactly the existing Result expression. The test
// expansion observes only its error, evaluating the real conversion once.
#[cfg(test)]
macro_rules! observe_policy_refusal {
    ($site:ident, $result:expr) => {
        $result.inspect_err(|_| record_policy_refusal(PolicyRefusal::$site))
    };
}
#[cfg(not(test))]
macro_rules! observe_policy_refusal {
    ($site:ident, $result:expr) => {
        $result
    };
}

/// Borrowed permission tied to the exact SERVER config owner, not its digest.
/// No Clone/Deserialize or constructor accepting a client policy/Manifest.
pub(super) struct ServerSourcePolicy<'a> {
    configuration: &'a OwnedCharged<json::ImportedValue>,
    workload: DecoderWorkload,
    limits: original_source::Limits,
    storage: super::sdk::SourceStorage,
}

impl<'a> ServerSourcePolicy<'a> {
    /// Call only after the existing server Experiment authentication/validation.
    /// This allocation-free function neither performs nor claims authentication.
    #[cfg(test)]
    pub(super) fn checked_public(
        server: &ExperimentDocument,
        configuration: &'a OwnedCharged<json::ImportedValue>,
        workload: DecoderWorkload,
        weights: WeightMode,
        execution: ExecutionPolicy,
    ) -> Result<Self, Error> {
        Self::bounded(
            server.budget.max_input_tokens,
            server.budget.max_new_tokens,
            configuration,
            workload,
            weights,
            execution,
        )
    }

    fn bounded(
        max_input: u64,
        max_output: u64,
        configuration: &'a OwnedCharged<json::ImportedValue>,
        workload: DecoderWorkload,
        weights: WeightMode,
        execution: ExecutionPolicy,
    ) -> Result<Self, Error> {
        if weights != WeightMode::Public
            || execution.range_policy != RangePolicy::Checked
            || !(1..=1024).contains(&execution.max_abs_activation)
            || workload.batch != 1
            || workload.max_input_tokens == 0
            || workload.max_new_tokens == 0
            || workload.max_new_tokens > 8
            || workload
                .max_input_tokens
                .checked_add(workload.max_new_tokens)
                .is_none_or(|n| n > 40)
            || workload.max_input_tokens > max_input
            || workload.max_new_tokens > max_output
            || configuration.payload().raw().is_empty()
            || configuration.payload().raw().len() > CONFIG_BYTES
        {
            return Err(Error::Bounds);
        }
        let document = configuration.payload().value();
        // SAME registered scalar preflight/defaults and phase-count formula.
        // The production caller prepays O*SOURCE_SCALAR_SUMMARY_WORK first.
        let summary =
            pllm_models::source_scalar_summary(document, workload).map_err(|_| Error::Bounds)?;
        if summary.operations_per_phase > DESCRIPTORS
            || summary.semantic_elements() > ORDINARY_LANES as u64
        {
            return Err(Error::Bounds);
        }
        // Permission covers this request's EXISTING feedback prefixes, not the
        // server's maximum client-input rows. Reuse the registered seven-product
        // summary for each (R+s,O-s), with no descriptors or tensor allocation.
        let mut max_tensor_elements = summary.semantic_elements();
        for step in 1..workload.max_new_tokens {
            let next = DecoderWorkload {
                max_input_tokens: workload
                    .max_input_tokens
                    .checked_add(step)
                    .ok_or(Error::Bounds)?,
                max_new_tokens: workload
                    .max_new_tokens
                    .checked_sub(step)
                    .ok_or(Error::Bounds)?,
                ..workload
            };
            let next =
                pllm_models::source_scalar_summary(document, next).map_err(|_| Error::Bounds)?;
            if next.operations_per_phase > DESCRIPTORS
                || next.semantic_elements() > ORDINARY_LANES as u64
            {
                return Err(Error::Bounds);
            }
            max_tensor_elements = max_tensor_elements.max(next.semantic_elements());
        }
        Ok(Self {
            configuration,
            workload,
            storage: super::sdk::SourceStorage::Expanded,
            limits: original_source::Limits {
                expansion: DecoderExpansionBudget {
                    max_layers: summary.layers,
                    max_feature_width: summary.feature_width(),
                    max_attention_heads: summary.attention_heads.max(summary.kv_heads),
                    max_vocabulary: summary.vocabulary,
                    max_tensor_elements,
                },
                factory: ConfigLowererLimits {
                    max_operations_per_phase: summary.operations_per_phase,
                    max_string_bytes: 1024,
                    max_attribute_nodes: 32768,
                    max_retained_strings: 1 << 20,
                    max_factory_bytes: MAX_ALLOCATION_BYTES,
                },
                max_work: SOURCE_WORK,
                max_working_payload: MAX_ALLOCATION_BYTES,
            },
        })
    }

    /// Resolve before moving this exact admitted config into original_source.
    /// These returned scalars are permissions, never construction authority.
    pub(super) fn limits_for(
        &self,
        configuration: &OwnedCharged<json::ImportedValue>,
        workload: DecoderWorkload,
    ) -> Result<original_source::Limits, Error> {
        if !std::ptr::eq(self.configuration, configuration)
            || workload.batch != self.workload.batch
            || workload.max_input_tokens != self.workload.max_input_tokens
            || workload.max_new_tokens != self.workload.max_new_tokens
        {
            return Err(Error::Binding);
        }
        Ok(self.limits)
    }

    /// Server bytes came through the SAME admitted C9 importer, not Manifest.
    /// This checks RESOURCE permission only; canonical server authentication and
    /// original public source snapshot verification are independent obligations.
    pub(super) fn from_server_json(
        server: &OwnedCharged<json::ImportedValue>,
        configuration: &'a OwnedCharged<json::ImportedValue>,
        manifest: Option<&serde_json::Value>,
        workload: DecoderWorkload,
    ) -> Result<Self, Error> {
        if !std::ptr::eq(server.budget(), configuration.budget())
            || server.payload().raw().len() > 32 << 10
        {
            return Err(Error::Binding);
        }
        let server = server.payload().value();
        let params = &server["pipeline"]["components"]["linear"]["params"];
        let storage = super::sdk::SourceStorage::from_params_bounded(params)
            .map_err(|_| Error::Binding)?;
        // The current sealed compact backend authenticates exactly two output
        // epochs. Other workloads refuse prospectively, never expanded fallback.
        if storage == super::sdk::SourceStorage::Compact && workload.max_new_tokens != 2 {
            return Err(Error::Binding);
        }
        if params["weights"].as_str() != Some("public")
            || params["range_policy"].as_str() != Some("checked")
        {
            return Err(Error::Binding);
        }
        let activation = observe_policy_refusal!(ServerActivation, params
            .get("max_abs_activation")
            .map_or(
                Some(u64::from(ExecutionPolicy::default().max_abs_activation)),
                |v| v.as_u64(),
            )
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(Error::Binding))?;
        if let Some(manifest) = manifest {
            if manifest.get("storage").is_some() {
                return Err(Error::Binding);
            }
            if manifest["weights"].as_str() != Some("public")
                || manifest["execution"]["range_policy"].as_str() != Some("checked")
                || manifest["execution"]["max_abs_activation"].as_u64()
                    != Some(u64::from(activation))
            {
                #[cfg(test)]
                record_policy_refusal(PolicyRefusal::ManifestBinding);
                return Err(Error::Binding);
            }
            if storage == super::sdk::SourceStorage::Compact
                && (manifest["execution"]["lookup"].as_str() != Some("per_token")
                    || manifest["execution"]
                        .get("selection")
                        .is_some_and(|v| v.as_str() != Some("expanded"))
                    || manifest["execution"]["peer_transport"].as_str() != Some("http"))
            {
                return Err(Error::Binding);
            }
        }
        let mut policy = Self::bounded(
            observe_policy_refusal!(InputBudget, server["budget"]["max_input_tokens"]
                .as_u64()
                .ok_or(Error::Binding))?,
            observe_policy_refusal!(OutputBudget, server["budget"]["max_new_tokens"]
                .as_u64()
                .ok_or(Error::Binding))?,
            configuration,
            workload,
            WeightMode::Public,
            ExecutionPolicy {
                range_policy: RangePolicy::Checked,
                max_abs_activation: activation,
                ..ExecutionPolicy::default()
            },
        )?;
        policy.storage = storage;
        Ok(policy)
    }
}

// Prepay the entire bounded summary loop BEFORE its first scalar visit. No
// failed/short request receives a partial-summary refund or a fresh source cap.
fn prepay_summaries(prior: u128, outputs: u64) -> Result<u64, Error> {
    if !(1..=8).contains(&outputs) {
        return Err(Error::Bounds);
    }
    let summary = outputs
        .checked_mul(pllm_models::SOURCE_SCALAR_SUMMARY_WORK)
        .ok_or(Error::Bounds)?;
    let prior = prior
        .checked_add(u128::from(summary))
        .and_then(|n| u64::try_from(n).ok())
        .ok_or(Error::Bounds)?;
    SOURCE_WORK.checked_sub(prior).ok_or(Error::Bounds)
}

/// Actual immutable owners, not a caller numeric prior-work baseline. Both the
/// real constructor and metadata-only query use this SAME nonrefundable debit.
pub(super) fn admitted_limits(
    server: &OwnedCharged<json::ImportedValue>,
    config: &OwnedCharged<json::ImportedValue>,
    manifest: Option<&OwnedCharged<json::ImportedValue>>,
    workload: DecoderWorkload,
) -> Result<original_source::Limits, Error> {
    Ok(admitted_choice(server, config, manifest, workload)?.0)
}

/// Same one cumulative permission computation; the selector follows the SAME
/// retained admitted server/config owners, never client Manifest bytes.
pub(super) fn admitted_choice(
    server: &OwnedCharged<json::ImportedValue>,
    config: &OwnedCharged<json::ImportedValue>,
    manifest: Option<&OwnedCharged<json::ImportedValue>>,
    workload: DecoderWorkload,
) -> Result<(original_source::Limits, super::sdk::SourceStorage), Error> {
    let visits = policy_work(server, config, manifest, workload)?;
    let remaining = SOURCE_WORK.checked_sub(visits).ok_or(Error::Bounds)?;
    choice_at_limit(server, config, manifest, workload, remaining)
}

/// Native bootstrap pays the SAME policy fee on its existing original ledger.
/// C9 config work was conservatively prepaid before parsing; no second reported
/// JSON debit and no synthetic reduced/new ledger is used here.
pub(super) fn bootstrap_choice(
    server: &OwnedCharged<json::ImportedValue>,
    prepared: &original_source::PrivatePreparedConfiguration,
    manifest: Option<&OwnedCharged<json::ImportedValue>>,
    workload: DecoderWorkload,
) -> Result<(original_source::Limits, super::sdk::SourceStorage), Error> {
    let config = prepared.configuration();
    let visits = policy_work(server, config, manifest, workload)?;
    prepared.prepay_policy(visits).map_err(|_| Error::Bounds)?;
    choice_at_limit(server, config, manifest, workload, SOURCE_WORK)
}

fn policy_work(
    server: &OwnedCharged<json::ImportedValue>,
    config: &OwnedCharged<json::ImportedValue>,
    manifest: Option<&OwnedCharged<json::ImportedValue>>,
    workload: DecoderWorkload,
) -> Result<u64, Error> {
    if !std::ptr::eq(server.budget(), config.budget()) {
        return Err(Error::Binding);
    }
    if ORDINARY_LANES != super::MAX_VALUES
        || PUBLIC_ELEMENTS != super::MAX_PUBLIC_SOURCE_VALUES as u64
    {
        return Err(Error::Bounds);
    }
    let manifest_work = match manifest {
        Some(m) => {
            if !std::ptr::eq(m.budget(), config.budget()) {
                return Err(Error::Binding);
            }
            m.payload().resources().work.total
        }
        None => 0,
    };
    // Full original C9 server import + a second full borrowed-policy envelope;
    // Manifest C9 work and exact byte comparisons. Logical visits, not std CPU.
    let prior = server
        .payload()
        .resources()
        .work
        .total
        .checked_mul(2)
        .and_then(|n| n.checked_add(manifest_work))
        .and_then(|n| n.checked_add(config.payload().raw().len() as u128))
        .ok_or(Error::Bounds)?;
    // Prepay BEFORE the shared scalar summary. Its permission stays reduced for
    // the first factory and all subsequent source-root epochs, no credit/reset.
    let remaining = prepay_summaries(prior, workload.max_new_tokens)?;
    SOURCE_WORK.checked_sub(remaining).ok_or(Error::Bounds)
}

fn choice_at_limit(
    server: &OwnedCharged<json::ImportedValue>,
    config: &OwnedCharged<json::ImportedValue>,
    manifest: Option<&OwnedCharged<json::ImportedValue>>,
    workload: DecoderWorkload,
    remaining: u64,
) -> Result<(original_source::Limits, super::sdk::SourceStorage), Error> {
    if let Some(m) = manifest {
        if observe_policy_refusal!(Descriptor,
            m.payload().value()["tensors"].as_object().ok_or(Error::Binding))?.len() > DESCRIPTORS {
            return Err(Error::Bounds);
        }
    }
    let policy = ServerSourcePolicy::from_server_json(
        server,
        config,
        manifest.map(|m| m.payload().value()),
        workload,
    )?;
    let mut limits = policy.limits_for(config, workload)?;
    limits.max_work = remaining;
    Ok((limits, policy.storage))
}

#[cfg(test)]
#[path = "source_policy_tests.rs"]
mod tests;

#[cfg(test)]
mod storage_selector_tests {
    use super::*;
    use pllm_garble::shared_allocation::OwnedBudget;
    use serde_json::json;

    #[test]
    fn bounded_storage_selector_keeps_server_policy_binding_parity() {
        let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let configuration = json!({"model_type":"qwen2","hidden_size":4,
            "intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,
            "num_key_value_heads":1,"vocab_size":7,"max_position_embeddings":64,
            "hidden_act":"silu","rms_norm_eps":0.000001,"rope_theta":10000,
            "tie_word_embeddings":true,"use_sliding_window":false});
        let config = import(&root, &configuration);
        let workload = DecoderWorkload {
            batch: 1, max_input_tokens: 4, max_new_tokens: 2,
        };
        for (case, params, expected) in super::super::sdk::source_storage_selector_cases() {
            let document = json!({"pipeline":{"components":{"linear":{"params":params}}},
                "budget":{"max_input_tokens":32,"max_new_tokens":8}});
            let server = import(&root, &document);
            let result = ServerSourcePolicy::from_server_json(&server, &config, None, workload)
                .map(|policy| policy.storage);
            match expected {
                Ok(storage) => assert!(matches!(result, Ok(actual) if actual == storage),
                    "{case}: {document}"),
                Err(_) => assert!(matches!(result, Err(Error::Binding)),
                    "{case}: {document}"),
            }
        }
    }

    // Same admitted JSON fixture pattern as source_policy_tests.rs. No factory,
    // source authority or request quotation is exercised by these definitions.
    fn import(root: &OwnedBudget, value: &serde_json::Value) -> OwnedCharged<json::ImportedValue> {
        let raw = serde_json::to_vec(value).unwrap();
        let source = root.charge_external(raw.capacity()).unwrap()
            .try_build(|_| Ok(raw)).unwrap();
        json::quote(source, root.charge_external(json::bootstrap_bytes().unwrap()).unwrap(),
            json::Limits {
                max_source_bytes: 1 << 20, max_nodes: 65536, max_depth: 16,
                max_string_bytes: 1 << 20, max_number_bytes: 64,
                max_number_work: 100_000_000, max_work: 1_000_000_000,
                max_payload_bytes: 8 << 20,
            }).unwrap().construct().unwrap()
    }
}
