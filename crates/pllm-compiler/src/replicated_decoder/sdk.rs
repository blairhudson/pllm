//! Native capability and bounded source admission for replicated execution.
use super::{program, ExecutionPolicy, PeerTransport, Program, RangePolicy, WeightMode};
use crate::{ExperimentDeployment, ExperimentDocument, ExperimentPipeline};
use pllm_types::canonical_bytes;
use std::sync::Arc;

// Inactive layout inventory only; no selector call or admission authority.
#[allow(dead_code)]
#[path = "sdk_source_storage_capacity.rs"]
mod source_storage_capacity;
#[allow(unused_imports)]
pub(crate) use source_storage_capacity::{SDK_SELECTOR_BYTES, SDK_SELECTOR_NOMINAL_MAX};

pub const PROTOCOL: &str = "pllm/puma-three-party-decoder/v1";
pub const TOPOLOGY: &str = "pllm/three-party-replicated/v1";
pub const STATE: &str = "pllm/replicated-private-prefix/v1";
pub const NUMERIC: &str = "puma.source-q18.rmsnorm-epsilon1.full-prefix.final-greedy-ids.v1";
pub const PUBLIC_NUMERIC: &str =
    "puma.public-q18.rmsnorm-epsilon1.full-prefix.batched-final-greedy-ids.v1";
pub const CHECKED_NUMERIC: &str =
    "puma.public-q18.checked-range.rmsnorm-epsilon1.full-prefix.final-greedy-ids.v1";

/// Compiler-native opt-in only. Not a discoverable component, SDK route or a
/// constructor from a compiled Program. Source config lineage is not checkpoint
/// authentication: the actual immutable PublicSource is independently checked.
#[doc(hidden)]
pub struct SourceRequestProgram(std::sync::Arc<Program>);

#[doc(hidden)]
pub use program::source_entry::SourceRequestImport;

/// Private construction choice, not an arithmetic policy or Manifest field.
/// Canonical expanded components omit it, preserving their original identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SourceStorage {
    Expanded,
    Compact,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SourceStorageError {
    UnsupportedCompactComposition,
    NoncanonicalChoice,
}

impl SourceStorageError {
    fn message(self) -> &'static str {
        match self {
            Self::UnsupportedCompactComposition =>
                "unsupported compact replicated storage composition",
            Self::NoncanonicalChoice =>
                "noncanonical replicated storage choice",
        }
    }
}

impl SourceStorage {
    pub(crate) fn from_params_bounded(
        params: &serde_json::Value,
    ) -> Result<Self, SourceStorageError> {
        match params.get("storage") {
            None => Ok(Self::Expanded),
            Some(value) if value.as_str() == Some("compact") => {
                if params["weights"].as_str() != Some("public")
                    || params["range_policy"].as_str() != Some("checked")
                    || !params["max_abs_activation"]
                        .as_u64()
                        .is_some_and(|v| (1..=1024).contains(&v))
                    || params.get("lookup").is_some()
                    || params.get("selection").is_some()
                    || params.get("peer_transport").is_some()
                {
                    return Err(SourceStorageError::UnsupportedCompactComposition);
                }
                Ok(Self::Compact)
            }
            _ => Err(SourceStorageError::NoncanonicalChoice),
        }
    }

    pub(crate) fn from_params(params: &serde_json::Value) -> Result<Self, String> {
        Self::from_params_bounded(params).map_err(|error| error.message().into())
    }
    fn component_params(
        self,
        weights: WeightMode,
        execution: ExecutionPolicy,
    ) -> serde_json::Value {
        let mut value = execution.component_params(weights);
        if self == Self::Compact {
            value
                .as_object_mut()
                .expect("component object")
                .insert("storage".into(), serde_json::json!("compact"));
        }
        value
    }
}

fn component_policy(
    mut params: serde_json::Value,
) -> Result<(WeightMode, ExecutionPolicy, SourceStorage), String> {
    let storage = SourceStorage::from_params(&params)?;
    params
        .as_object_mut()
        .ok_or("invalid replicated component")?
        .remove("storage");
    let (weights, execution) = ExecutionPolicy::from_component(params)?;
    Ok((weights, execution, storage))
}

/// Read only the already authenticated/admitted Experiment's construction mode.
/// This grants no source, input, Program or public snapshot authority.
pub(crate) fn source_storage(document: &ExperimentDocument) -> Result<SourceStorage, String> {
    let params = &document
        .pipeline
        .components
        .get("linear")
        .ok_or("missing replicated linear component")?
        .params;
    Ok(
        component_policy(
            serde_json::to_value(params).map_err(|_| "invalid replicated component")?,
        )?
        .2,
    )
}

impl SourceRequestProgram {
    pub(in crate::replicated_decoder) fn snapshot_directory(
        &self,
    ) -> Result<
        &Arc<super::program::source_entry::snapshot_directory::OwnedSnapshotDirectory>,
        super::Error,
    > {
        self.0
            .compact_storage()
            .ok_or(super::Error::Binding)?
            .snapshot_directory()
    }
    // The only compact wrapper constructor consumes the genuine pending source
    // funnel. There is deliberately no constructor taking an arbitrary Program.
    pub(super) fn finish_compact(import: SourceRequestImport) -> Result<Self, super::Error> {
        Ok(Self(
            import.compile_compact_storage()?.into_source_program()?,
        ))
    }
    pub(crate) fn collection_phase(
        &self,
        guard: &mut pllm_garble::shared_allocation::OwnedExternalCharge,
        bytes: usize,
        visits: u64,
    ) -> Result<(), super::Error> {
        self.0
            .compact_storage()
            .ok_or(super::Error::Binding)?
            .collection_phase(guard, bytes, visits)
    }
    pub(crate) fn input_count(&self) -> usize {
        self.0.input_count()
    }
    /// Test-only wrapper lens; production borrows the actual retained Program
    /// during its mutable collection phase to avoid overlapping owner borrows.
    /// Actual retained unpublished header, not a rebuilt descriptor. Publisher
    /// serializes final `program().digest()` in its wire Manifest, not zero here.
    #[cfg(test)]
    pub(crate) fn source_manifest(&self) -> Result<&super::Manifest, super::Error> {
        self.0
            .compact_storage()
            .ok_or(super::Error::Binding)?
            .source_manifest()
    }
    /// No plan copy/JSON roundtrip, guard extraction or manufactured request
    /// permit. The complete call consumes its source/admission even on failure.
    #[allow(clippy::too_many_arguments)]
    pub fn construct(
        original: crate::original_source::OriginalSourcePlan,
        manifest: pllm_garble::shared_allocation::OwnedCharged<super::Manifest>,
        public: std::sync::Arc<super::PublicSource>,
        registry_guard: pllm_garble::shared_allocation::OwnedExternalCharge,
        imports_guard: pllm_garble::shared_allocation::OwnedExternalCharge,
        controller: pllm_garble::shared_allocation::OwnedExternalCharge,
        limits: crate::original_source::Limits,
        cap: usize,
    ) -> Result<Self, super::Error> {
        use super::source_registry::{self, SourceConstructionOwners};
        use std::mem::size_of;
        if !std::ptr::eq(manifest.budget(), original.budget()) {
            return Err(super::Error::Binding);
        }
        let dto = manifest.payload();
        let minimum = std::mem::size_of_val(manifest.payload())
            .checked_add(dto.schema.capacity())
            .and_then(|n| n.checked_add(dto.config.capacity()))
            .and_then(|n| n.checked_add(size_of::<Self>()))
            .ok_or(super::Error::Bounds)?;
        let minimum = minimum
            .checked_add(source_registry::source_metadata_bytes(
                &dto.tensors,
                &dto.norms,
            )?)
            .ok_or(super::Error::Bounds)?;
        if manifest.charged_bytes() < minimum {
            return Err(super::Error::Bounds);
        }
        let baseline = original
            .budget()
            .used_bytes()
            .checked_sub(registry_guard.payload_bytes())
            .ok_or(super::Error::Bounds)?;
        let owners = SourceConstructionOwners {
            manifest: dto,
            incoming: None,
            public: Some(&public),
            retained_baseline_bytes: baseline,
        };
        let program = program::source_entry::compile(
            original,
            owners,
            std::sync::Arc::clone(&public),
            program::source_entry::EntryGuards {
                registry: registry_guard,
                imports: imports_guard,
                controller,
            },
            limits,
            cap,
        )?;
        Ok(Self(program))
    }

    pub fn program(&self) -> &std::sync::Arc<Program> {
        &self.0
    }

    /// Existing original setup/runtime/PRSS are the only execution constructors.
    /// Consuming this wrapper issues no BODY handoff or transport-drain proof.
    pub fn worker(
        self,
        runtime: super::puma::multiply::PartyRuntime,
        session: [u8; 32],
    ) -> Result<super::Worker, super::Error> {
        self.0.source_request_worker(runtime, session)
    }
}

pub(crate) fn policy(
    document: &ExperimentDocument,
) -> Result<(WeightMode, ExecutionPolicy), String> {
    let (weights, execution, _) = policy_with_storage(document)?;
    Ok((weights, execution))
}

fn policy_with_storage(
    document: &ExperimentDocument,
) -> Result<(WeightMode, ExecutionPolicy, SourceStorage), String> {
    let params = &document
        .pipeline
        .components
        .get("linear")
        .ok_or("missing replicated linear component")?
        .params;
    component_policy(serde_json::to_value(params).unwrap())
}

pub(crate) fn selected(pipeline: &ExperimentPipeline) -> bool {
    pipeline
        .components
        .values()
        .any(|v| matches!(v.component.as_str(), PROTOCOL | TOPOLOGY | STATE))
}
pub(crate) fn validate(document: &ExperimentDocument) -> Result<(), String> {
    let (weights, execution) = policy(document)?;
    let storage = source_storage(document)?;
    let expected = [
        (
            "linear",
            PROTOCOL,
            storage.component_params(weights, execution),
        ),
        ("topology", TOPOLOGY, serde_json::json!({})),
        ("state", STATE, serde_json::json!({})),
        ("kernels", "pllm/cpu", serde_json::json!({"threads":1})),
    ];
    if document.pipeline.components.len() != expected.len()
        || !matches!(
            document.pipeline.model.kind.as_str(),
            "huggingface" | "safetensors"
        )
        || !matches!(document.deployment, ExperimentDeployment::Local { .. })
        || !(1..=32).contains(&document.budget.max_input_tokens)
        || !(1..=8).contains(&document.budget.max_new_tokens)
        || !(1..=64).contains(&document.budget.requests)
    {
        return Err("replicated source, deployment or workload is unsupported".into());
    }
    for (slot, id, params) in expected {
        let item = document
            .pipeline
            .components
            .get(slot)
            .ok_or("incomplete replicated composition")?;
        if item.component != id || serde_json::to_value(&item.params).unwrap() != params {
            return Err("incompatible replicated component or numeric choice".into());
        }
    }
    Ok(())
}

pub fn source_contract(
    experiment: &[u8],
    config: &[u8],
    rows: usize,
    outputs: usize,
    source: &str,
    tokenizer: &str,
) -> Result<Vec<u8>, String> {
    if experiment.is_empty() || experiment.len() > 32 << 10 {
        return Err("replicated Experiment byte bound".into());
    }
    crate::resolve_experiment(experiment)?;
    let document: ExperimentDocument =
        serde_json::from_slice(experiment).map_err(|_| "invalid replicated Experiment")?;
    validate(&document)?;
    for pin in [source, tokenizer] {
        if pin.len() != 64
            || !pin
                .bytes()
                .all(|v| v.is_ascii_digit() || (b'a'..=b'f').contains(&v))
        {
            return Err("invalid replicated source pin".into());
        }
    }
    if rows == 0
        || rows as u64 > document.budget.max_input_tokens
        || outputs == 0
        || outputs as u64 > document.budget.max_new_tokens
    {
        return Err("replicated request exceeds Experiment".into());
    }
    let (weights, execution, storage) = policy_with_storage(&document)?;
    let envelope = (
        document.budget.max_input_tokens as usize,
        document.budget.max_new_tokens as usize,
    );
    if (rows, outputs) != envelope {
        Program::source_plan_and_shapes(config, envelope.0, envelope.1, weights, execution, storage)?;
    }
    let (plan, shapes) =
        Program::source_plan_and_shapes(config, rows, outputs, weights, execution, storage)?;
    let head = plan
        .prefill
        .operations
        .iter()
        .find(|v| v.operator == pllm_models::ModelOperator::OutputHead)
        .ok_or("missing full head")?;
    let width = shapes[head.attributes["weight"]
        .as_str()
        .ok_or("missing head weight")?][1];
    let size = shapes
        .values()
        .map(|v| v.iter().product::<usize>() * 4)
        .sum::<usize>();
    let mut contract = serde_json::json!({"schema_version":"pllm.replicated.sdk-contract.v1",
        "configuration":crate::configuration_digest_bytes(experiment),"composition":crate::pipeline_digest(&document.pipeline),
        "source_lock":source,"tokenizer":tokenizer,"numeric_profile":NUMERIC,"plan":plan,
        "source_shapes":shapes,"source_float32_bytes":size,"input_rows":rows,"decode_steps":outputs-1,
        "selection_prefix_rows":(rows..rows+outputs).collect::<Vec<_>>(),
        "vocabulary":head.output_shape[1],"width":width,"execution_payload_estimate_bytes":192usize<<20});
    if weights == WeightMode::Public {
        contract["weights"] = serde_json::json!("public");
        contract["numeric_profile"] = serde_json::json!(PUBLIC_NUMERIC);
        contract["decoder_resources"] =
            serde_json::json!({"profile":"pllm.puma.public-source-capacity.v1"});
        contract["public_weight_snapshot_bytes_per_worker"] = serde_json::json!(size * 2);
        contract["public_weight_read_buffer_bytes"] = serde_json::json!(65536);
    }
    if !execution.is_default() {
        contract["execution"] = serde_json::to_value(execution).unwrap();
    }
    if execution.range_policy == RangePolicy::Checked {
        contract["numeric_profile"] = serde_json::json!(CHECKED_NUMERIC);
    }
    if execution.peer_transport == PeerTransport::Streams {
        contract["peer_stream_workspace_bytes_per_worker"] = serde_json::json!(8usize << 20);
    }
    Ok(canonical_bytes(&contract))
}

// Shared regression inputs only, not another selector or production policy.
#[cfg(test)]
pub(super) fn source_storage_selector_cases() -> Vec<(
    &'static str,
    serde_json::Value,
    Result<SourceStorage, SourceStorageError>,
)> {
    use serde_json::json;
    let base = json!({"weights":"public","range_policy":"checked",
        "max_abs_activation":1,"storage":"compact"});
    let mut expanded = base.clone();
    expanded.as_object_mut().unwrap().remove("storage");
    let mut cases = vec![
        ("absent storage", expanded, Ok(SourceStorage::Expanded)),
        ("compact minimum", base.clone(), Ok(SourceStorage::Compact)),
    ];
    let mut maximum = base.clone();
    maximum["max_abs_activation"] = json!(1024);
    cases.push(("compact maximum", maximum, Ok(SourceStorage::Compact)));
    for key in ["weights", "range_policy", "max_abs_activation"] {
        let mut params = base.clone();
        params.as_object_mut().unwrap().remove(key);
        cases.push((key, params, Err(SourceStorageError::UnsupportedCompactComposition)));
    }
    for (key, value) in [
        ("weights", json!("private")),
        ("weights", json!(null)),
        ("range_policy", json!("static")),
        ("range_policy", json!(false)),
        ("max_abs_activation", json!(0)),
        ("max_abs_activation", json!(1025)),
        ("max_abs_activation", json!(-1)),
        ("max_abs_activation", json!(1.5)),
        ("max_abs_activation", json!("1")),
        ("max_abs_activation", json!(null)),
        ("max_abs_activation", json!(true)),
        ("max_abs_activation", json!([])),
        ("max_abs_activation", json!({})),
        ("lookup", json!("per_token")),
        ("lookup", json!(null)),
        ("selection", json!("expanded")),
        ("selection", json!(null)),
        ("peer_transport", json!("http")),
        ("peer_transport", json!(null)),
    ] {
        let mut params = base.clone();
        params[key] = value;
        cases.push((key, params, Err(SourceStorageError::UnsupportedCompactComposition)));
    }
    for value in [json!(null), json!(false), json!(true), json!(0), json!(-1),
        json!(1.5), json!([]), json!(["compact"]), json!({}),
        json!({"storage":"compact"}), json!(""), json!("expanded"),
        json!("unknown"), json!("Compact"), json!("compact ")] {
        let mut params = base.clone();
        params["storage"] = value;
        cases.push(("invalid storage", params, Err(SourceStorageError::NoncanonicalChoice)));
    }
    cases
}

#[cfg(test)]
mod source_contract_reuse_tests {
    use super::*;
    use serde_json::{json, Value};

    const SOURCE: &str = "1111111111111111111111111111111111111111111111111111111111111111";
    const TOKENIZER: &str = "2222222222222222222222222222222222222222222222222222222222222222";

    fn fixture(max_positions: usize) -> (ExperimentDocument, Vec<u8>) {
        let document = serde_json::from_value(json!({
            "schema":"pllm.experiment.v2", "name":"source-contract-reuse",
            "pipeline":{"model":{"source":"generated-source-contract-fixture"},"components":{
                "linear":{"component":PROTOCOL,"params":{
                    "weights":"public","range_policy":"checked","max_abs_activation":1}},
                "topology":{"component":TOPOLOGY,"params":{}},
                "state":{"component":STATE,"params":{}},
                "kernels":{"component":"pllm/cpu","params":{"threads":1}}}},
            "deployment":{"kind":"local","root":"."},
            "budget":{"requests":1,"max_input_tokens":4,"max_new_tokens":2}
        }))
        .unwrap();
        let config = canonical_bytes(&json!({
            "model_type":"qwen2", "hidden_size":2, "intermediate_size":2,
            "num_hidden_layers":1, "num_attention_heads":1, "num_key_value_heads":1,
            "head_dim":2, "vocab_size":3, "tie_word_embeddings":false,
            "hidden_act":"silu", "attention_bias":true, "rms_norm_eps":"0.000001",
            "max_position_embeddings":max_positions, "rope_theta":10000,
            "attention_dropout":0.0, "use_sliding_window":false,
            "use_cache":true, "max_window_layers":1
        }));
        (document, config)
    }

    #[test]
    fn source_contract_bytes_match_separate_shapes_and_plan() {
        let (document, config) = fixture(64);
        let experiment = canonical_bytes(&document);
        let (weights, execution) = policy(&document).unwrap();
        for (rows, outputs) in [(4, 2), (3, 2), (4, 1)] {
            // Legacy recipe: admit envelope, admit actual shapes, lower actual again.
            Program::source_shapes_with_policy(&config, 4, 2, weights, execution).unwrap();
            let shapes =
                Program::source_shapes_with_policy(&config, rows, outputs, weights, execution)
                    .unwrap();
            let plan = program::lower_with_weights(&config, rows, outputs, weights).unwrap();
            let size = shapes
                .values()
                .map(|shape| shape.iter().product::<usize>() * 4)
                .sum::<usize>();
            let expected: Value = json!({
                "schema_version":"pllm.replicated.sdk-contract.v1",
                "configuration":crate::configuration_digest_bytes(&experiment),
                "composition":crate::pipeline_digest(&document.pipeline),
                "source_lock":SOURCE, "tokenizer":TOKENIZER, "numeric_profile":CHECKED_NUMERIC,
                "plan":plan, "source_shapes":shapes, "source_float32_bytes":size,
                "input_rows":rows, "decode_steps":outputs-1,
                "selection_prefix_rows":(rows..rows+outputs).collect::<Vec<_>>(),
                "vocabulary":3, "width":2, "execution_payload_estimate_bytes":192usize<<20,
                "weights":"public", "execution":execution,
                "decoder_resources":{"profile":"pllm.puma.public-source-capacity.v1"},
                "public_weight_snapshot_bytes_per_worker":size*2,
                "public_weight_read_buffer_bytes":65536
            });
            let actual = source_contract(&experiment, &config, rows, outputs, SOURCE, TOKENIZER)
                .unwrap();
            assert_eq!(actual, canonical_bytes(&expected), "{rows}+{outputs}");
        }
    }

    #[test]
    fn source_contract_keeps_envelope_refusal_and_error_precedence() {
        let (document, config) = fixture(4);
        let experiment = canonical_bytes(&document);
        let (weights, execution) = policy(&document).unwrap();
        // Smaller valid request still refuses when the Experiment envelope cannot lower.
        Program::source_shapes_with_policy(&config, 3, 1, weights, execution).unwrap();
        let envelope =
            Program::source_shapes_with_policy(&config, 4, 2, weights, execution).unwrap_err();
        let oversized_actual =
            Program::source_shapes_with_policy(&config, 4, 1, weights, execution).unwrap_err();
        assert_ne!(envelope, oversized_actual);
        for (rows, outputs) in [(4, 2), (3, 1), (4, 1)] {
            assert_eq!(
                source_contract(&experiment, &config, rows, outputs, SOURCE, TOKENIZER)
                    .unwrap_err(),
                envelope,
                "{rows}+{outputs}"
            );
        }
        for (experiment, source, tokenizer, expected) in [
            (&[][..], "", "", "replicated Experiment byte bound"),
            (
                experiment.as_slice(),
                "",
                TOKENIZER,
                "invalid replicated source pin",
            ),
            (
                experiment.as_slice(),
                SOURCE,
                "",
                "invalid replicated source pin",
            ),
            (
                experiment.as_slice(),
                SOURCE,
                TOKENIZER,
                "replicated request exceeds Experiment",
            ),
        ] {
            assert_eq!(
                source_contract(experiment, &[], 0, 1, source, tokenizer).unwrap_err(),
                expected
            );
        }
    }

    #[test]
    fn compact_source_contract_relaxes_only_view_preflight() {
        let config = include_bytes!("../../../../tests/fixtures/qwen25_0_5b_config.json");
        let (fixture, _) = fixture(64);
        let mut document = serde_json::to_value(fixture).unwrap();
        document["budget"]["max_input_tokens"] = json!(32);
        let refusal = |document: &Value, rows, outputs| {
            source_contract(
                &canonical_bytes(document),
                config,
                rows,
                outputs,
                SOURCE,
                TOKENIZER,
            )
            .unwrap_err()
        };
        let view_limit = "replicated compiler view payload limit";
        assert_eq!(refusal(&document, 32, 2), view_limit);

        document["pipeline"]["components"]["linear"]["params"]["storage"] = json!("compact");
        let lookup_limit = "replicated public lookup operation count 2160340 exceeds limit 1048576";
        assert_eq!(refusal(&document, 32, 2), lookup_limit);
        // Smaller actual request must still preflight the declared envelope.
        assert_eq!(refusal(&document, 4, 2), lookup_limit);

        // Final prefix of 34 rows exceeds even the relaxed view estimate.
        document["budget"]["max_new_tokens"] = json!(3);
        assert_eq!(refusal(&document, 32, 3), view_limit);
    }
}

#[cfg(test)]
mod storage_tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn bounded_storage_selector_preserves_legacy_results_and_error_text() {
        for (case, params, expected) in source_storage_selector_cases() {
            assert_eq!(SourceStorage::from_params_bounded(&params), expected,
                "{case}: {params}");
            let legacy = match expected {
                Ok(storage) => Ok(storage),
                Err(SourceStorageError::UnsupportedCompactComposition) =>
                    Err("unsupported compact replicated storage composition".to_owned()),
                Err(SourceStorageError::NoncanonicalChoice) =>
                    Err("noncanonical replicated storage choice".to_owned()),
            };
            assert_eq!(SourceStorage::from_params(&params), legacy, "{case}: {params}");
        }
        for params in [json!({}), json!({"weights":"private","lookup":null})] {
            assert_eq!(SourceStorage::from_params_bounded(&params), Ok(SourceStorage::Expanded));
            assert_eq!(SourceStorage::from_params(&params), Ok(SourceStorage::Expanded));
        }
    }

    #[test]
    fn source_epsilon_retained_under_checked_epsilon_one_contract() {
        let document: ExperimentDocument = serde_json::from_value(json!({
            "schema":"pllm.experiment.v2", "name":"epsilon-adaptation",
            "pipeline":{"model":{"source":"generated-epsilon-fixture"},"components":{
                "linear":{"component":PROTOCOL,"params":{
                    "weights":"public","range_policy":"checked","max_abs_activation":1}},
                "topology":{"component":TOPOLOGY,"params":{}},
                "state":{"component":STATE,"params":{}},
                "kernels":{"component":"pllm/cpu","params":{"threads":1}}}},
            "deployment":{"kind":"local","root":"."},
            "budget":{"requests":1,"max_input_tokens":4,"max_new_tokens":2}
        })).unwrap();
        let experiment = canonical_bytes(&document);
        crate::resolve_experiment(&experiment).unwrap();
        validate(&document).unwrap();
        let (weights, execution) = policy(&document).unwrap();
        assert_eq!(weights, WeightMode::Public);
        assert_eq!(execution.range_policy, RangePolicy::Checked);

        // Generated full-depth, small-width source configuration only. No
        // checkpoint, native body, admission ticket or source custody is made.
        let base_config = json!({
            "model_type":"qwen2", "hidden_size":2, "intermediate_size":2,
            "num_hidden_layers":24, "num_attention_heads":1, "num_key_value_heads":1,
            "head_dim":2, "vocab_size":3, "tie_word_embeddings":false,
            "hidden_act":"silu", "attention_bias":true,
            "max_position_embeddings":64, "rope_theta":10000,
            "attention_dropout":0.0, "use_sliding_window":false,
            "use_cache":true, "max_window_layers":24
        });
        let mut expected_weights = std::collections::BTreeSet::new();
        expected_weights.insert("model.norm.weight".to_owned());
        for layer in 0..24 {
            for norm in ["input_layernorm", "post_attention_layernorm"] {
                expected_weights.insert(format!("model.layers.{layer}.{norm}.weight"));
            }
        }
        assert_eq!(expected_weights.len(), 49);
        let assert_norms = |plan: &pllm_models::DecoderPlan, epsilon: &str| {
            for phase in [&plan.prefill, &plan.decode] {
                let norms = phase.operations.iter()
                    .filter(|op| op.operator == pllm_models::ModelOperator::RmsNorm)
                    .collect::<Vec<_>>();
                assert_eq!(norms.len(), 49);
                let mut weights = std::collections::BTreeSet::new();
                for op in norms {
                    let weight = op.attributes["weight"].as_str().unwrap();
                    assert_eq!(op.attributes, json!({"epsilon":epsilon,
                        "weight":weight,"weight_offset":0}));
                    weights.insert(weight.to_owned());
                }
                assert_eq!(weights, expected_weights);
            }
        };
        let mut observed = Vec::new();
        for (epsilon, binary32, encoded) in [
            ("0.000001", 0x3586_37bd, 0_i64),
            ("0.000003814697038251324556767940521240234375", 0x367f_ffff, 0),
            ("0.000003814697265625", 0x3680_0000, 1),
            ("0.00000762939453125", 0x3700_0000, 2),
        ] {
            // Fresh configuration BEFORE lowering/commitment. These well-formed
            // raw pins exercise SDK semantics/canonicalization only: this API
            // does not authenticate a checkpoint or issue source custody.
            let mut config = base_config.clone();
            config["rms_norm_eps"] = json!(epsilon);
            assert_eq!(epsilon.parse::<f32>().unwrap().to_bits(), binary32);
            let mut without_epsilon = config.clone();
            without_epsilon.as_object_mut().unwrap().remove("rms_norm_eps");
            assert_eq!(without_epsilon, base_config);
            let config_bytes = canonical_bytes(&config);
            let bytes = source_contract(&experiment, &config_bytes, 4, 2,
                &"1".repeat(64), &"2".repeat(64)).unwrap();
            let contract: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(bytes, canonical_bytes(&contract));
            assert_eq!(contract["numeric_profile"], CHECKED_NUMERIC);
            assert_eq!(contract["input_rows"], 4);
            assert_eq!(contract["decode_steps"], 1);
            assert_eq!(contract["selection_prefix_rows"], json!([4, 5]));
            assert_eq!(contract["configuration"], json!(crate::configuration_digest_bytes(&experiment)));
            assert_eq!(contract["execution"], serde_json::to_value(execution).unwrap());
            assert!(CHECKED_NUMERIC.contains("rmsnorm-epsilon1"));
            assert!(!CHECKED_NUMERIC.contains("source-exact"));
            // Source F32 encoding is independently checked by publisher scan
            // tests. Even encoded 2 declares the same effective epsilon-one
            // policy; retained source epsilon is not a native factory argument.
            if encoded == 2 {
                assert_ne!(encoded, 1);
                assert_eq!(contract["numeric_profile"],
                    "puma.public-q18.checked-range.rmsnorm-epsilon1.full-prefix.final-greedy-ids.v1");
            }
            let plan: pllm_models::DecoderPlan =
                serde_json::from_value(contract["plan"].clone()).unwrap();
            assert_norms(&plan, epsilon);
            observed.push((config_bytes, bytes, plan.config_digest));
        }
        for (i, left) in observed.iter().enumerate() {
            for right in &observed[i + 1..] {
                assert_ne!(left.0, right.0);
                assert_ne!(left.1, right.1);
                assert_ne!(left.2, right.2);
            }
        }
        // Numeric-JSON literal from source_geometry/stage_t/producer_tests.rs::
        // stage_t_producer_pinned_compact_candidate_configured_grant_layout.
        // Synthetic canonical/reformatted config and placeholder pins only:
        // no checkpoint authentication, actual range measurement, factory
        // funding or trained execution is established by this SDK contract.
        let pinned_config: serde_json::Value = serde_json::from_slice(br#"{
  "architectures": ["Qwen2ForCausalLM"], "attention_dropout": 0.0,
  "bos_token_id": 151643, "eos_token_id": 151645, "hidden_act": "silu",
  "hidden_size": 896, "initializer_range": 0.02, "intermediate_size": 4864,
  "max_position_embeddings": 32768, "max_window_layers": 21, "model_type": "qwen2",
  "num_attention_heads": 14, "num_hidden_layers": 24, "num_key_value_heads": 2,
  "rms_norm_eps": 1e-06, "rope_theta": 1000000.0, "sliding_window": 32768,
  "tie_word_embeddings": true, "torch_dtype": "bfloat16",
  "transformers_version": "4.43.1", "use_cache": true,
  "use_sliding_window": false, "vocab_size": 151936
}"#).unwrap();
        assert!(pinned_config["rms_norm_eps"].is_number());
        let source_epsilon = pinned_config["rms_norm_eps"].to_string();
        let source_f32 = source_epsilon.parse::<f32>().unwrap();
        assert_eq!(source_f32.to_bits(), 0x3586_37bd);
        // Independent toward-zero Q18 word, distinct from fixed effective +1.
        // Not a clamp: the existing encoded-2 controls retain epsilon-one too.
        assert_eq!((source_f32 * (1u32 << 18) as f32) as i64, 0);
        let config_bytes = canonical_bytes(&pinned_config);
        let source_pin = "1".repeat(64);
        let bytes = source_contract(&experiment, &config_bytes, 4, 2,
            &source_pin, &"2".repeat(64)).unwrap();
        let contract: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(bytes, canonical_bytes(&contract));
        assert_eq!(contract["numeric_profile"], CHECKED_NUMERIC);
        assert_eq!(contract["execution"], serde_json::to_value(execution).unwrap());
        assert_eq!(contract["configuration"], json!(crate::configuration_digest_bytes(&experiment)));
        assert_eq!(contract["source_lock"], source_pin);
        assert_eq!(contract["input_rows"], 4);
        assert_eq!(contract["decode_steps"], 1);
        assert_eq!(contract["selection_prefix_rows"], json!([4, 5]));
        assert_eq!(contract["width"], 896);
        assert_eq!(contract["vocabulary"], 151936);
        let plan: pllm_models::DecoderPlan =
            serde_json::from_value(contract["plan"].clone()).unwrap();
        assert_norms(&plan, &source_epsilon);
        for phase in [&plan.prefill, &plan.decode] {
            for op in phase.operations.iter()
                .filter(|op| op.operator == pllm_models::ModelOperator::RmsNorm)
            {
                let weight = op.attributes["weight"].as_str().unwrap();
                assert_eq!(contract["source_shapes"][weight], json!([896]));
                assert_eq!(op.output_shape.last(), Some(&896));
            }
        }
        // Existing unsupported_or_redundant_storage_choices_refuse covers real
        // unsupported composition rejection; no source-exact policy is added.
    }

    #[test]
    fn storage_omission_preserves_canonical_component_bytes() {
        for params in [
            json!({}),
            json!({"weights":"public"}),
            json!({"weights":"public","range_policy":"checked","max_abs_activation":1}),
        ] {
            let before = canonical_bytes(&params);
            let (weights, execution, storage) = component_policy(params.clone()).unwrap();
            assert_eq!(storage, SourceStorage::Expanded);
            assert_eq!(
                canonical_bytes(&storage.component_params(weights, execution)),
                before
            );
        }
    }
    #[test]
    fn compact_is_composition_bound_not_arithmetic_policy() {
        let params = json!({"weights":"public","range_policy":"checked","max_abs_activation":1,"storage":"compact"});
        let (weights, execution, storage) = component_policy(params.clone()).unwrap();
        assert_eq!(storage, SourceStorage::Compact);
        assert_eq!(storage.component_params(weights, execution), params);
        assert!(serde_json::to_value(execution)
            .unwrap()
            .get("storage")
            .is_none());
        assert_ne!(
            canonical_bytes(&params),
            canonical_bytes(&execution.component_params(weights))
        );
    }
    #[test]
    fn unsupported_or_redundant_storage_choices_refuse() {
        let base = json!({"weights":"public","range_policy":"checked","max_abs_activation":1,"storage":"compact"});
        for (key, value) in [
            ("storage", json!("expanded")),
            ("storage", json!(true)),
            ("storage", json!("unknown")),
            ("weights", json!("private")),
            ("range_policy", json!("static")),
            ("lookup", json!("trie")),
            ("selection", json!("tiled")),
            ("peer_transport", json!("streams")),
            ("max_abs_activation", json!(0)),
        ] {
            let mut candidate = base.clone();
            candidate[key] = value;
            assert!(component_policy(candidate).is_err(), "{key}");
        }
    }
}
