//! Source-independent Legacy Compact gate witness, not Stage T or cache binding.
//! A test-only stop after successful admission leaves construction unobserved.
use super::*;

// Python-canonical public metadata literal also documented by the Stage T layout
// test. Here it enters the ordinary shared importer/request quote, not its layout
// oracle. No config file, checkpoint, tokenizer, source lookup or model scan.
const CONFIG: &[u8] = br#"{"architectures":["Qwen2ForCausalLM"],"attention_dropout":0.0,"bos_token_id":151643,"eos_token_id":151645,"hidden_act":"silu","hidden_size":896,"initializer_range":0.02,"intermediate_size":4864,"max_position_embeddings":32768,"max_window_layers":21,"model_type":"qwen2","num_attention_heads":14,"num_hidden_layers":24,"num_key_value_heads":2,"rms_norm_eps":1e-06,"rope_theta":1000000.0,"sliding_window":32768,"tie_word_embeddings":true,"torch_dtype":"bfloat16","transformers_version":"4.43.1","use_cache":true,"use_sliding_window":false,"vocab_size":151936}"#;

fn effective_experiment() -> Vec<u8> {
    // Exact 870 canonical bytes generated with installed pllm imported BEFORE
    // sys.path.append("."); examples.papers.puma_trained.exact_token_recipe(
    // "/synthetic/offline/qwen-4plus2/snapshot")["target"].with_params(
    // deployment__root="/synthetic/benchmark-trial/roles"). Rehydrate its model
    // experiment via installed Experiment.from_spec(...).canonical_bytes().
    // This models benchmark_response_target's deployment-root rewrite, NOT an
    // observed trial path, actual cache binding, source pin validation or rendered
    // token count. Declaration generation opens no checkpoint/config/tokenizer.
    br#"{"budget":{"max_input_tokens":4,"max_new_tokens":2,"requests":1},"deployment":{"kind":"local","root":"/synthetic/benchmark-trial/roles"},"name":"puma-trained-exact-token-candidate","pipeline":{"components":{"kernels":{"component":"pllm/cpu","params":{"threads":1}},"linear":{"component":"pllm/puma-three-party-decoder/v1","params":{"max_abs_activation":256,"range_policy":"checked","storage":"compact","weights":"public"}},"state":{"component":"pllm/replicated-private-prefix/v1","params":{}},"topology":{"component":"pllm/three-party-replicated/v1","params":{}}},"model":{"expected_checkpoint_digest":"f69322057253c4fb853c10e73da5d84111262e0fb1edba33933b9e5b8caf59fd","local_files_only":true,"model_id":"Qwen/Qwen2.5-0.5B-Instruct","revision":"7ae557604adf67be50417f59c2c2f167def9a775","source":"/synthetic/offline/qwen-4plus2/snapshot"}},"schema":"pllm.experiment.v2"}"#.to_vec()
}

#[derive(Default)]
struct Observation {
    after_imports: Option<usize>,
    bootstrap: Option<usize>,
    quote_refusal: Option<String>,
    aggregate: Option<(usize, usize, usize)>,
    gate: Option<(usize, Result<(), String>)>,
}

thread_local! {
    static OBSERVATION: std::cell::RefCell<Option<Observation>> = const {
        std::cell::RefCell::new(None)
    };
}

pub(super) fn record_imports(
    root: &OwnedBudget, controller: &OwnedExternalCharge,
    experiment: &OwnedCharged<json::ImportedValue>, config: &OwnedCharged<json::ImportedValue>,
) {
    OBSERVATION.with_borrow_mut(|slot| {
        if let Some(observation) = slot {
            assert!(controller.is_for(root.budget()));
            assert!(std::ptr::eq(experiment.budget(), root.budget()));
            assert!(std::ptr::eq(config.budget(), root.budget()));
            assert_eq!(controller.payload_bytes(),
                geometry_controller_floor().unwrap() + additional_controller_bytes().unwrap());
            observation.after_imports = Some(root.budget().used_bytes());
        }
    });
}

pub(super) fn record_bootstrap(bootstrap: usize) {
    OBSERVATION.with_borrow_mut(|slot| {
        if let Some(observation) = slot { observation.bootstrap = Some(bootstrap); }
    });
}

pub(super) fn record_quote_refusal(error: &original_source::Error) {
    OBSERVATION.with_borrow_mut(|slot| {
        if let Some(observation) = slot { observation.quote_refusal = Some(format!("{error:?}")); }
    });
}

pub(super) fn record_aggregate(used: usize, bootstrap: usize, working: usize) {
    OBSERVATION.with_borrow_mut(|slot| {
        if let Some(observation) = slot {
            observation.aggregate = Some((used, bootstrap, working));
        }
    });
}

#[derive(Debug)]
struct StopBeforeConstruct;

pub(super) fn record_gate<E: std::fmt::Debug>(phase: usize, admission: &Result<(), E>) {
    let stop = OBSERVATION.with_borrow_mut(|slot| {
        if let Some(observation) = slot {
            observation.gate = Some((phase,
                admission.as_ref().map(|()| ()).map_err(|error| format!("{error:?}"))));
            return admission.is_ok();
        }
        false
    });
    // Only this active witness stops, and only AFTER the real admit_peak call.
    // This unwind is test containment, never a fabricated production refusal.
    // Bypass the panic hook without changing any global hook state.
    if stop { std::panic::resume_unwind(Box::new(StopBeforeConstruct)); }
}

struct Probe;
impl Drop for Probe {
    fn drop(&mut self) { OBSERVATION.with_borrow_mut(|slot| *slot = None); }
}

#[test]
fn legacy_compact_qwen_24_layer_4_plus_2_first_geometry_gate() {
    // Actual ordinary preparation, candidate=false, extra bytes/work=0. Probes
    // record real gates, then stop before construct on admission success; no
    // alternate issuer, Stage T seed or test-only work payer.
    // Their diagnostic locals/formatting are not a production tariff or ABI proof.
    // This pinned fixture must reach a real admission pass and typed safety stop;
    // earlier refusal diagnostics must never make this regression test green.
    let experiment = effective_experiment();
    assert_eq!(experiment.len(), 870);
    assert_eq!(CONFIG.len(), 557);
    assert_eq!(MAX_PROGRAM_BYTES, 67_108_864);
    assert_eq!(MAX_ALLOCATION_BYTES, MAX_PROGRAM_BYTES);
    let headers = HEADER_FACTORIES.with(|n| n.get());
    let directories = snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
    OBSERVATION.with_borrow_mut(|slot| {
        assert!(slot.is_none());
        *slot = Some(Observation::default());
    });
    let _probe = Probe;
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        GeometryOwner::prepare(&experiment, CONFIG, 4, 2)
    }));
    assert_eq!(HEADER_FACTORIES.with(|n| n.get()), headers);
    assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(), directories);
    let observation = OBSERVATION.with_borrow_mut(|slot| slot.take().unwrap());
    let after_imports = observation.after_imports.expect("refused before import probe; gate unobserved");
    let bootstrap = observation.bootstrap.expect("refused before bootstrap probe; gate unobserved");
    if let Some(error) = observation.quote_refusal {
        assert!(observation.aggregate.is_none());
        assert!(observation.gate.is_none());
        assert!(matches!(result, Ok(Err(Error::Binding))));
        eprintln!("Legacy Compact synthetic Qwen 24-layer 4+2: \
            first_refusal=quote_request underlying={error} outward=Binding \
            used_after_controller_and_imports={after_imports} replaced_boot_payload={bootstrap} \
            working_charge_bytes=unavailable signed_cap_slack=unavailable; \
            admit_peak=unobserved actual_cache_binding=false construct=unobserved; \
            no later geometry or production authorization");
        panic!("pinned fixture requires real admit_peak pass; quote_request refused");
    }
    let (used, replaced, working) = observation.aggregate.expect("refused before aggregate probe; gate unobserved");
    assert_eq!(replaced, bootstrap);
    // Replace PAYLOAD only, never charged_bytes/guard or config/import/controller.
    let phase = used.checked_sub(replaced).unwrap().checked_add(working).unwrap();
    let slack = 67_108_864i128.checked_sub(i128::try_from(phase).unwrap()).unwrap();
    let admitted = matches!(&observation.gate, Some((_, Ok(()))));
    let verdict = match observation.gate {
        Some((admitted_phase, Ok(()))) => {
            assert_eq!(admitted_phase, phase);
            assert!(slack >= 0);
            match result {
                Err(stop) => assert!(stop.is::<StopBeforeConstruct>(), "unexpected panic after gate"),
                Ok(_) => panic!("successful admission did not reach test-only safety stop"),
            }
            "admit_peak=pass production_refusal=none test_only_stop=before_construct"
        }
        Some((refused_phase, Err(error))) => {
            assert_eq!(refused_phase, phase);
            assert!(slack >= 0, "aggregate_phase would refuse before admit_peak");
            assert!(matches!(result, Ok(Err(Error::Bounds))));
            eprintln!("admit_peak underlying={error}");
            "admit_peak=refusal first_refusal=admit_peak outward=Bounds test_only_stop=false"
        }
        None => {
            assert!(slack < 0, "aggregate fits but real admit_peak verdict unobserved");
            assert!(matches!(result, Ok(Err(Error::Bounds))));
            "admit_peak=unobserved first_refusal=aggregate_phase outward=Bounds test_only_stop=false"
        }
    };
    eprintln!("Legacy Compact synthetic Qwen 24-layer 4+2: {verdict} \
        used_after_controller_and_imports={after_imports} used_bytes={used} \
        replaced_boot_payload={replaced} working_charge_bytes={working} phase_bytes={phase} \
        cap_bytes=67108864 signed_cap_slack={slack}; actual_cache_binding=false; \
        construct=unobserved; no later geometry or production authorization");
    assert!(admitted, "pinned fixture requires real admit_peak pass and typed safety stop");
}
