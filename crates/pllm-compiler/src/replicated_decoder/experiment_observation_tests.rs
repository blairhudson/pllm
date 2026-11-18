use super::*;
use crate::{original_source, plan_input::json as c9};
use crate::replicated_decoder::{sdk::source_storage_selector_cases, stage_t_header, Manifest};
use pllm_garble::shared_allocation::{OwnedBudget, OwnedCharged, OwnedExternalCharge, MAX_ALLOCATION_BYTES};
use pllm_models::DecoderWorkload;
use std::mem::size_of;
use super::super::{admitted_choice, choice_at_limit, policy_work, Error, PolicyRefusal, POLICY_REFUSAL, SOURCE_WORK};

fn observe_policy<T>(call: impl FnOnce() -> T) -> (T, Option<PolicyRefusal>) {
    struct Scope(Option<Option<PolicyRefusal>>);
    impl Drop for Scope {
        fn drop(&mut self) {
            POLICY_REFUSAL.with(|slot| slot.set(self.0));
        }
    }
    // Per-thread and nestable; restore even if the real call/assertion unwinds.
    let _scope = Scope(POLICY_REFUSAL.with(|slot| slot.replace(Some(None))));
    let result = call();
    let refusal = POLICY_REFUSAL.with(|slot| slot.get().unwrap());
    (result, refusal)
}

const CONFIG: &[u8] = br#"{"model_type":"qwen2","hidden_size":4,"intermediate_size":8,"num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"vocab_size":7,"max_position_embeddings":64,"hidden_act":"silu","rms_norm_eps":0.000001,"rope_theta":10000,"tie_word_embeddings":true,"use_sliding_window":false}"#;
const WORKLOAD: DecoderWorkload = DecoderWorkload { batch: 1, max_input_tokens: 4, max_new_tokens: 2 };
const GOOD: &str = r#"{"weights":"public","range_policy":"checked","max_abs_activation":1}"#;
const WIDE_BUDGET: &str = r#"{"max_input_tokens":18446744073709551615,"max_new_tokens":8}"#;

fn quote(root: &OwnedBudget, bytes: &[u8]) -> Result<c9::ValueQuote, c9::Error> {
    let raw = root.charge_external(bytes.len()).unwrap().try_build(|_| Ok(bytes.to_vec())).unwrap();
    c9::quote(raw, root.charge_external(c9::bootstrap_bytes().unwrap()).unwrap(),
        original_source::byte_ingress_json_limits(32768))
}

fn ordinary(root: &OwnedBudget, bytes: &[u8]) -> OwnedCharged<c9::ImportedValue> {
    quote(root, bytes).unwrap().construct().unwrap()
}

fn local_facts(root: &OwnedBudget, raw: &[u8]) -> ExperimentFacts {
    // Independent C9 owner and quote. No phase, prepaid extraction or driver.
    let projected = c9::construct_for_test::<ExperimentProjection>(quote(root, raw).unwrap()).unwrap();
    assert_eq!(projected.payload().raw(), raw);
    *projected.payload().facts()
}

fn server(params: &str, budget: &str) -> String {
    format!(r#"{{ "pipeline": {{"components":{{"linear":{{ "params": {params} }} }} }}, "budget": {budget} }}"#)
}

fn expanded(activation: Activation) -> ExperimentFacts {
    ExperimentFacts {
        storage: Ok(SourceStorage::Expanded), public_weights: true, checked_range: true,
        activation, max_input_tokens: Some(u64::MAX), max_new_tokens: Some(8),
    }
}

const EMPTY: ExperimentFacts = ExperimentFacts {
    storage: Ok(SourceStorage::Expanded), public_weights: false, checked_range: false,
    activation: Activation::Absent, max_input_tokens: None, max_new_tokens: None,
};

#[test]
fn experiment_projection_literal_facts_last_decoded_key_and_ancestor_win() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let config = ordinary(&root, CONFIG);
    let valid = expanded(Activation::Explicit(1));
    let compact = ExperimentFacts { storage: Ok(SourceStorage::Compact), ..valid };
    for (raw, expected) in [
        ("null", EMPTY), ("[]", EMPTY), ("17", EMPTY),
        (r#"{"pipeline":[],"budget":0}"#, EMPTY),
        (r#"{"pipeline.components.linear.params":{"weights":"public","range_policy":"checked"},"budget.max_input_tokens":1}"#, EMPTY),
        (r#"{"pipeline":{"components":{"linear":{"params":{"weights":"private","\u0077eights":"public","range_policy":"checked","max_abs_activation":null,"max_abs_\u0061ctivation":1,"storage":false,"\u0073torage":"compact"}}}},"budget":{"max_input_tokens":9,"max_input_to\u006bens":18446744073709551615,"max_new_tokens":8}}"#, compact),
        (r#"{"pipeline":{"components":{"linear":{"params":{"\u0077eights":"public","weights":"private","range_policy":"checked","max_abs_activation":1,"max_abs_\u0061ctivation":null,"storage":"compact","\u0073torage":false}}}},"budget":{"max_input_tokens":18446744073709551615,"max_new_tokens":8}}"#,
            ExperimentFacts { storage: Err(SourceStorageError::NoncanonicalChoice), public_weights: false, ..expanded(Activation::Invalid) }),
        (r#"{"pipeline":[{"ignored":{"nested":[[[[[[[["deep"]]]]]]]]}}],"pipel\u0069ne":{"components":{"linear":{"params":{"weights":"public","range_policy":"checked","max_abs_activation":1}}}},"budget":{"max_input_tokens":18446744073709551615,"max_new_tokens":8}}"#, valid),
        (r#"{"pipel\u0069ne":{"components":{"linear":{"params":{"weights":"public","range_policy":"checked","max_abs_activation":1}}}},"pipeline":[{"ignored":{"nested":[[[[[[[["deep"]]]]]]]]}}]}"#, EMPTY),
    ] {
        let imported = ordinary(&root, raw.as_bytes());
        let facts = local_facts(&root, raw.as_bytes());
        assert_eq!(facts, expected, "{raw}");
        let choice = admitted_choice(&imported, &config, None, WORKLOAD).map(|(_, storage)| storage);
        let expected_choice = if expected.public_weights { expected.storage.map_err(|_| Error::Binding) } else { Err(Error::Binding) };
        assert_eq!(choice, expected_choice, "{raw}");
    }
}

#[test]
fn experiment_projection_preserves_storage_selector_typed_errors() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let config = ordinary(&root, CONFIG);
    for (case, params, expected) in source_storage_selector_cases() {
        let raw = server(&params.to_string(), WIDE_BUDGET);
        let input = ordinary(&root, raw.as_bytes());
        assert_eq!(local_facts(&root, raw.as_bytes()).storage, expected, "{case}: {params}");
        assert_eq!(admitted_choice(&input, &config, None, WORKLOAD).map(|(_, storage)| storage),
            expected.map_err(|_| Error::Binding), "{case}: {params}");
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reject {
    Descriptor,
    ServerActivation,
    ManifestBinding,
    InputBudget,
    OutputBudget,
    Bounded,
}
impl Reject {
    fn site(self) -> Option<PolicyRefusal> {
        match self {
            Self::Descriptor => Some(PolicyRefusal::Descriptor),
            Self::ServerActivation => Some(PolicyRefusal::ServerActivation),
            Self::ManifestBinding => Some(PolicyRefusal::ManifestBinding),
            Self::InputBudget => Some(PolicyRefusal::InputBudget),
            Self::OutputBudget => Some(PolicyRefusal::OutputBudget),
            Self::Bounded => None,
        }
    }

    fn outward(self) -> Error {
        match self {
            Self::Bounded => Error::Bounds,
            _ => Error::Binding,
        }
    }
}

// Independent, deliberately restricted interpretation fixture: Expanded with
// public/checked fields, optional matching manifest or one bad descriptor or
// manifest field, and the known configuration/workload domain used below.
fn fixture_stage(facts: ExperimentFacts, malformed_descriptor: bool, manifest_activation: Option<u32>,
    config_valid: bool, workload: DecoderWorkload) -> Result<(), Reject> {
    assert_eq!(facts.storage, Ok(SourceStorage::Expanded));
    assert!(facts.public_weights && facts.checked_range);
    if malformed_descriptor { return Err(Reject::Descriptor); }
    let activation = match facts.activation {
        Activation::Absent => super::super::ExecutionPolicy::default().max_abs_activation,
        Activation::Explicit(n) => n,
        Activation::Invalid => return Err(Reject::ServerActivation),
    };
    if manifest_activation.is_some_and(|n| n != activation) { return Err(Reject::ManifestBinding); }
    let max_input = facts.max_input_tokens.ok_or(Reject::InputBudget)?;
    let max_output = facts.max_new_tokens.ok_or(Reject::OutputBudget)?;
    if !config_valid || !(1..=1024).contains(&activation) || workload.batch != 1 ||
        max_input < workload.max_input_tokens || max_output < workload.max_new_tokens {
        return Err(Reject::Bounded);
    }
    Ok(())
}

fn header_conversion(facts: ExperimentFacts) -> Result<u32, Error> {
    match facts.activation {
        Activation::Explicit(n) => Ok(n),
        Activation::Absent | Activation::Invalid => Err(Error::Binding),
    }
}

#[test]
fn experiment_projection_activation_budget_policy_and_header_interpretation() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let config = ordinary(&root, CONFIG);
    for (literal, activation, header, stage) in [
        (None, Activation::Absent, Err(Error::Binding), Ok(())),
        (Some("null"), Activation::Invalid, Err(Error::Binding), Err(Reject::ServerActivation)),
        (Some("-1"), Activation::Invalid, Err(Error::Binding), Err(Reject::ServerActivation)),
        (Some("1.0"), Activation::Invalid, Err(Error::Binding), Err(Reject::ServerActivation)),
        (Some("1.5"), Activation::Invalid, Err(Error::Binding), Err(Reject::ServerActivation)),
        (Some("4294967296"), Activation::Invalid, Err(Error::Binding), Err(Reject::ServerActivation)),
        (Some("0"), Activation::Explicit(0), Ok(0), Err(Reject::Bounded)),
        (Some("1025"), Activation::Explicit(1025), Ok(1025), Err(Reject::Bounded)),
        (Some("1024"), Activation::Explicit(1024), Ok(1024), Ok(())),
    ] {
        let activation_member = literal.map_or(String::new(), |n| format!(r#", "max_abs_activation": {n}"#));
        let params = format!(r#"{{"weights":"public","range_policy":"checked"{activation_member}}}"#);
        let raw = server(&params, WIDE_BUDGET);
        let facts = local_facts(&root, raw.as_bytes());
        assert_eq!(facts, expanded(activation));
        assert_eq!(header_conversion(facts), header);
        assert_eq!(fixture_stage(facts, false, None, true, WORKLOAD), stage);
        let input = ordinary(&root, raw.as_bytes());
        let (actual, refusal) = observe_policy(|| admitted_choice(&input, &config, None, WORKLOAD));
        assert_eq!(refusal, stage.err().and_then(Reject::site), "{literal:?}");
        match stage {
            Ok(()) => {
                let (limits, storage) = actual.unwrap();
                assert_eq!(storage, SourceStorage::Expanded);
                assert_eq!((limits.expansion.max_layers, limits.expansion.max_feature_width,
                    limits.expansion.max_attention_heads, limits.expansion.max_vocabulary,
                    limits.expansion.max_tensor_elements, limits.factory.max_operations_per_phase),
                    (1, 8, 2, 7, 50, 34));
                let fee = 2 * input.payload().resources().work.total + CONFIG.len() as u128
                    + 2 * u128::from(pllm_models::SOURCE_SCALAR_SUMMARY_WORK);
                assert_eq!(u128::from(limits.max_work), u128::from(SOURCE_WORK) - fee);
                let policy = super::super::ServerSourcePolicy::from_server_json(&input, &config, None, WORKLOAD).unwrap();
                assert_eq!(policy.limits_for(&config, DecoderWorkload { max_input_tokens: 5, ..WORKLOAD }).err(), Some(Error::Binding));
            }
            Err(reason) => assert_eq!(actual.err(), Some(reason.outward())),
        }
    }
    for (budget, input, output, stage) in [
        (r#"{"max_input_tokens":"4","max_new_tokens":false}"#, None, None, Reject::InputBudget),
        (r#"{"max_input_tokens":4,"max_new_tokens":[]}"#, Some(4), None, Reject::OutputBudget),
        (r#"{"max_input_tokens":3,"max_new_tokens":2}"#, Some(3), Some(2), Reject::Bounded),
    ] {
        let raw = server(GOOD, budget);
        let facts = local_facts(&root, raw.as_bytes());
        assert_eq!(facts, ExperimentFacts {max_input_tokens: input, max_new_tokens: output, ..expanded(Activation::Explicit(1))});
        assert_eq!(fixture_stage(facts, false, None, true, WORKLOAD), Err(stage));
        let input = ordinary(&root, raw.as_bytes());
        let (actual, refusal) = observe_policy(|| admitted_choice(&input, &config, None, WORKLOAD));
        assert_eq!(actual.err(), Some(stage.outward()), "{budget}");
        assert_eq!(refusal, stage.site(), "{budget}");
    }
}

#[test]
fn experiment_projection_legacy_policy_keeps_descriptor_and_config_refusal_precedence() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let bad_config = ordinary(&root, b"null");
    let good_config = ordinary(&root, CONFIG);
    // An over-count descriptor cannot be an ordinary C9 fixture: more than
    // 65,536 entries already exceed its scanner's node cap (and backing limit).
    let descriptor = ordinary(&root, br#"{"tensors":[],"weights":"public","execution":{"range_policy":"checked","max_abs_activation":2}}"#);
    let mismatch = ordinary(&root, br#"{"tensors":{},"weights":"public","execution":{"range_policy":"checked","max_abs_activation":2}}"#);
    for (params, budget, manifest, config, malformed_descriptor, manifest_activation, stage) in [
        (r#"{"weights":"public","range_policy":"checked","max_abs_activation":null}"#, "[]", Some(&descriptor), &bad_config, true, Some(2), Reject::Descriptor),
        (GOOD, "[]", Some(&descriptor), &bad_config, true, Some(2), Reject::Descriptor),
        (GOOD, WIDE_BUDGET, Some(&descriptor), &bad_config, true, Some(2), Reject::Descriptor),
        (r#"{"weights":"public","range_policy":"checked","max_abs_activation":null}"#, "[]", None, &bad_config, false, None, Reject::ServerActivation),
        (r#"{"weights":"public","range_policy":"checked","max_abs_activation":null}"#, "[]", Some(&mismatch), &bad_config, false, Some(2), Reject::ServerActivation),
        (GOOD, "[]", Some(&mismatch), &bad_config, false, Some(2), Reject::ManifestBinding),
        (GOOD, "[]", None, &bad_config, false, None, Reject::InputBudget),
        (GOOD, r#"{"max_input_tokens":4,"max_new_tokens":[]}"#, None, &bad_config, false, None, Reject::OutputBudget),
        (GOOD, WIDE_BUDGET, None, &bad_config, false, None, Reject::Bounded),
    ] {
        let raw = server(params, budget);
        let facts = local_facts(&root, raw.as_bytes());
        assert_eq!(fixture_stage(facts, malformed_descriptor, manifest_activation, false, WORKLOAD), Err(stage));
        let input = ordinary(&root, raw.as_bytes());
        let fee = policy_work(&input, config, manifest, WORKLOAD).unwrap();
        let (actual, refusal) = observe_policy(||
            choice_at_limit(&input, config, manifest, WORKLOAD, SOURCE_WORK - fee));
        assert_eq!(actual.err(), Some(stage.outward()), "{raw}");
        assert_eq!(refusal, stage.site(), "{raw}");
    }
    let raw = server(GOOD, WIDE_BUDGET);
    let input = ordinary(&root, raw.as_bytes());
    let wrong_workload = DecoderWorkload {batch: 2, ..WORKLOAD};
    let (accepted, refusal) = observe_policy(|| admitted_choice(&input, &good_config, None, WORKLOAD));
    assert!(accepted.is_ok());
    assert_eq!(refusal, None);
    assert_eq!(fixture_stage(local_facts(&root, raw.as_bytes()), false, None, true, wrong_workload), Err(Reject::Bounded));
    let (actual, refusal) = observe_policy(|| admitted_choice(&input, &good_config, None, wrong_workload));
    assert_eq!(actual.err(), Some(Error::Bounds));
    assert_eq!(refusal, None);
}

#[test]
fn experiment_projection_server_activation_precedes_manifest_weights_and_range_policy() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let config = ordinary(&root, CONFIG);
    // These manifest flags are outside fixture_stage's restricted domain. Use
    // actual refusal markers, not its activation-only manifest interpretation.
    // Empty object descriptors and activation 1 otherwise bind to GOOD.
    for (case, manifest, manifest_valid) in [
        ("matching manifest", r#"{"tensors":{},"weights":"public","execution":{"range_policy":"checked","max_abs_activation":1}}"#, true),
        ("invalid manifest weights only", r#"{"tensors":{},"weights":"private","execution":{"range_policy":"checked","max_abs_activation":1}}"#, false),
        ("invalid manifest range_policy only", r#"{"tensors":{},"weights":"public","execution":{"range_policy":"unchecked","max_abs_activation":1}}"#, false),
    ] {
        let manifest = ordinary(&root, manifest.as_bytes());
        for (params, activation, expected) in [
            (r#"{"weights":"public","range_policy":"checked","max_abs_activation":null}"#,
                Activation::Invalid, Some(PolicyRefusal::ServerActivation)),
            (GOOD, Activation::Explicit(1),
                if manifest_valid { None } else { Some(PolicyRefusal::ManifestBinding) }),
        ] {
            let raw = server(params, WIDE_BUDGET);
            assert_eq!(local_facts(&root, raw.as_bytes()), expanded(activation), "{case}: {raw}");
            let input = ordinary(&root, raw.as_bytes());
            let (actual, refusal) = observe_policy(||
                admitted_choice(&input, &config, Some(&manifest), WORKLOAD));
            assert_eq!(refusal, expected, "{case}: {raw}");
            match expected {
                Some(_) => assert_eq!(actual.err(), Some(Error::Binding), "{case}: {raw}"),
                None => assert_eq!(actual.unwrap().1, SourceStorage::Expanded, "{case}: {raw}"),
            }
        }
    }
}

#[test]
fn experiment_projection_quote_and_construct_refuse_ignored_or_displaced_invalids() {
    let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = root.budget().used_bytes();
    let deep = format!(r#"{{"ignored":{}0{},"ignored":null}}"#, "[".repeat(17), "]".repeat(17));
    let too_wide = format!(r#"{{"ignored":{},"ignored":null}}"#, "1".repeat(65));
    for (raw, error) in [
        (br#"{"ignored":[0,],"ignored":null}"#.as_slice(), c9::Error::Syntax),
        (br#"{"pipeline":{"unused":"\ud800"},"pipeline":null}"#, c9::Error::Syntax),
        (deep.as_bytes(), c9::Error::DepthLimit),
        (too_wide.as_bytes(), c9::Error::NumberLimit),
    ] {
        // Neither consuming factory can be called: invalid even before build.
        for _ in 0..2 {
            assert!(matches!(quote(&root, raw), Err(actual) if actual == error));
        }
        assert_eq!(root.budget().used_bytes(), baseline);
    }
    let raw = br#"{"ignored":["before",1e9999],"\u0069gnored":null}"#;
    assert!(matches!(quote(&root, raw).unwrap().construct(), Err(c9::Error::InvalidNumber)));
    assert!(matches!(c9::construct_for_test::<ExperimentProjection>(quote(&root, raw).unwrap()), Err(c9::Error::InvalidNumber)));
    assert_eq!(root.budget().used_bytes(), baseline);
}

#[test]
fn experiment_projection_legacy_header_admits_manifest_resize_and_copy_before_activation() {
    use crate::replicated_decoder::MAX_PROGRAM_BYTES;
    use original_source::OriginalSourcePlan;

    let cases = [
        ("manifest resize one short", Some(false), None, Err(Error::Bounds)),
        ("copy peak one short", Some(true), None, Err(Error::Bounds)),
        ("absent after copy", None, None, Err(Error::Binding)),
        ("null after copy", None, Some("null"), Err(Error::Binding)),
        ("zero explicit, no range check", None, Some("0"), Ok(0)),
        ("1025 explicit, no range check", None, Some("1025"), Ok(1025)),
    ];
    for (case, short, activation, conversion) in cases {
        let root = OwnedBudget::new(MAX_PROGRAM_BYTES).unwrap();
        let baseline = root.budget().used_bytes();
        let config = ordinary(&root, CONFIG);
        let valid = ordinary(&root, server(GOOD, WIDE_BUDGET).as_bytes());
        let (limits, _) = admitted_choice(&valid, &config, None, WORKLOAD).unwrap();
        drop(valid);
        let bootstrap = original_source::bootstrap_bytes(&config, limits).unwrap();
        let original = original_source::quote(config, root.charge_external(bootstrap).unwrap(), WORKLOAD, limits)
            .unwrap().construct().unwrap();
        let member = activation.map_or(String::new(), |n| format!(r#", "max_abs_activation":{n}"#));
        let raw = server(&format!(r#"{{"weights":"public","range_policy":"checked"{member}}}"#), WIDE_BUDGET);
        let facts = local_facts(&root, raw.as_bytes());
        let input = ordinary(&root, raw.as_bytes());
        let m = root.charge_external(0).unwrap();
        let collection = root.charge_external(0).unwrap();
        let growth = (size_of::<Manifest>() + "pllm.replicated-decoder.manifest.v1".len() + CONFIG.len())
            .max(OriginalSourcePlan::compiler_metadata_control_bytes().unwrap());
        let pressure = short.map(|copy| {
            let free = growth + if copy { original_source::BOOTSTRAP_CONFIG_BYTES } else { 0 } - 1;
            root.charge_external(MAX_PROGRAM_BYTES - root.budget().used_bytes() - free - size_of::<OwnedExternalCharge>()).unwrap()
        });
        let used = root.budget().used_bytes();
        let result = stage_t_header(&original, &input, &root, 4, 2, [0; 32], [0; 32], [0; 32], m, collection);
        assert_eq!(result.as_ref().map(|_| ()).map_err(|e| *e), conversion.map(|_| ()), "{case}");
        assert_eq!(header_conversion(facts), match short { Some(_) => Err(Error::Binding), None => conversion });
        if short == Some(true) {
            // Real M growth was admitted; the next copy allowance no longer fit.
            assert_eq!(root.budget().admitted_peak_bytes(), used + growth, "{case}");
        }
        drop(result);
        drop(pressure);
        drop(input);
        drop(original);
        assert_eq!(root.budget().used_bytes(), baseline);
    }
}
