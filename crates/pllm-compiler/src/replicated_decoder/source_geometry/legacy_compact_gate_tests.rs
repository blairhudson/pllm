//! Source-independent Legacy Compact gate witness, not Stage T or cache binding.
//! Separate witnesses cover the geometry stop and ordinary pending capacity gate.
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

#[test]
fn legacy_compact_smollm2_32_plus_2_publisher_gate() {
    use crate::replicated_decoder::program::source_entry::ingress::seal_resize_probe;
    use crate::replicated_decoder::source::Publisher;

    // Public config only. Match the trained recipe without reading any tensors.
    let config = br#"{"architectures":["LlamaForCausalLM"],"attention_bias":false,"attention_dropout":0.0,"bos_token_id":1,"eos_token_id":2,"hidden_act":"silu","hidden_size":576,"initializer_range":0.041666666666666664,"intermediate_size":1536,"is_llama_config":true,"max_position_embeddings":8192,"mlp_bias":false,"model_type":"llama","num_attention_heads":9,"num_hidden_layers":30,"num_key_value_heads":3,"pad_token_id":2,"pretraining_tp":1,"rms_norm_eps":1e-05,"rope_interleaved":false,"rope_scaling":null,"rope_theta":100000,"tie_word_embeddings":true,"torch_dtype":"bfloat16","transformers.js_config":{"kv_cache_dtype":{"fp16":"float16","q4f16":"float16"}},"transformers_version":"4.42.3","use_cache":true,"vocab_size":49152}"#;
    let mut experiment: serde_json::Value = serde_json::from_slice(&effective_experiment()).unwrap();
    experiment["budget"]["max_input_tokens"] = 32.into();
    experiment["name"] = "puma-override".into();
    experiment["pipeline"]["model"] = serde_json::json!({
        "model_id": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "revision": "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        "expected_checkpoint_digest": "f6d35d210e8bfdd899ca0c6ad2bd75aedfab96cd41a3c79d4800833d863779cf",
        "source": "/synthetic/offline/smollm2/snapshot",
        "local_files_only": true,
    });
    let experiment = serde_json::to_vec(&experiment).unwrap();
    let probe = seal_resize_probe::arm_first();
    let result = Publisher::prepare_compact_source_request(
        &experiment, config, 32, 2, [2; 32], [3; 32],
    );
    assert!(result.is_ok(), "publisher refused: {:?}", result.err());
    let trace = probe.trace();
    use seal_resize_probe::Point;
    // The bounded probe captures the census and the start of collection.
    let reservation = trace.events.iter().flatten()
        .filter(|event| event.point == Point::BeforeDebit).nth(1).unwrap();
    assert!(reservation.used < reservation.requested && reservation.requested <= MAX_PROGRAM_BYTES);
    eprintln!("SmolLM2 32+2 compact publisher: reservation={} bytes, cap={} bytes",
        reservation.requested, MAX_PROGRAM_BYTES);
    drop(probe);

    // Match the SDK's first F32 frame, with zeros instead of checkpoint values.
    // Observe the work refusal before the source payload callback.
    let mut publisher = result.unwrap();
    publisher.compact_start().unwrap();
    let scan = publisher.shape_only_scan_work();
    assert_eq!((scan.values, scan.frames), (134_515_008, 32_893));
    let key = "model.embed_tokens.weight";
    assert_eq!(publisher.shapes()[0].0, key);
    let probe = seal_resize_probe::arm_first();
    let error = publisher.append(key, 0, &[0; 4096 * 4]).unwrap_err();
    assert!(error.contains("Bounds"), "{error}");
    let trace = probe.trace();
    let refusal = trace.events.iter().flatten()
        .find(|event| event.point == Point::DebitRefused).expect("first frame work refusal");
    assert!(refusal.visits > refusal.ledger.1.saturating_sub(refusal.ledger.0));
    assert!(!trace.events.iter().flatten().any(|event| event.point == Point::Callback));
    eprintln!("SmolLM2 first embedding frame: work={} paid={} limit={}",
        refusal.visits, refusal.ledger.0, refusal.ledger.1);
    let remaining = refusal.ledger.1 - refusal.ledger.0;
    eprintln!("SmolLM2 shape-only: {scan:?}, remaining_work={remaining}");
    assert!(scan.local_scan_work + scan.block_norm_work + scan.writer_work <= scan.total_work);
    publisher.compact_retire().unwrap();
}

#[test]
fn historical_qwen_wide_shape_comparator_refuses_capacity() {
    use sha2::{Digest as _, Sha256};

    use crate::original_source::authenticated_entry_witness::{Event, Scope};
    use crate::replicated_decoder::program::source_entry::ingress::{
        collected_header_probe, seal_resize_probe::{self, Point},
    };
    use crate::replicated_decoder::source::{BoundedCollection, Publisher};

    // Ordinary pending route only. In particular, do not activate OBSERVATION:
    // its geometry safety stop would prevent the actual constructor census.
    OBSERVATION.with_borrow(|slot| assert!(slot.is_none()));
    assert!(collected_header_probe::step().is_none(), "candidate route must stay inactive");
    let experiment = effective_experiment();
    assert_eq!((experiment.len(), CONFIG.len()), (870, 557));
    // Match the CLI dry-run Experiment after a synthetic trial-root rewrite.
    // Only this native witness exercises collection capacity, without a checkpoint.
    assert_eq!(
        format!("{:x}", Sha256::digest(&experiment)),
        "018b0a13ad133c27f7cf732a9d29c93acab921139567a4ad785573ccbbcc6553"
    );
    assert_eq!(MAX_PROGRAM_BYTES, 67_108_864);
    assert_eq!(MAX_ALLOCATION_BYTES, MAX_PROGRAM_BYTES);
    let headers = HEADER_FACTORIES.with(|n| n.get());
    let directories = snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
    let witness = Scope::start();
    // The ordinary entry creates its root internally. Bind at its first real
    // admission checkpoint, without retaining a root or sponsoring any bytes.
    let resize = seal_resize_probe::arm_first_collect_layout();
    let _historical = Publisher::arm_dense_constructor_operands_for_test(false);
    let result = Publisher::prepare_compact_source_request(
        &experiment, CONFIG, 4, 2, [2; 32], [3; 32],
    );
    assert!(matches!(result, Err(ref error) if error == "PUMA truncation rejected: Bounds"));
    assert_eq!(HEADER_FACTORIES.with(|n| n.get()), headers + 1);
    assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(), directories);

    let events = witness.events();
    let (before_first, before, after, first, quoted_base, quoted_request, amount, total, grant) =
        match events.as_slice() {
            [Event::FinalDebit { before_first, before, after, first, quoted_base,
                quoted_request, amount, total }, Event::Grant { snapshot }] =>
                (*before_first, *before, *after, *first, *quoted_base,
                    *quoted_request, *amount, *total, *snapshot),
            _ => panic!("expected exact final debit and grant, no authenticated graph entry"),
        };
    // Source identity and budget identity are different namespaces. Never
    // equate them or print either. Actual installed header checkpoints below
    // attest that its original, controller and both charges use one budget.
    assert!(after == grant, "grant must preserve final debit root/ledger/balance");
    let (paid, limit, burned) = grant.balance.expect("grant ledger available");
    assert!(!burned && paid <= limit);
    for snapshot in [before_first, before, after] {
        assert!(snapshot.root == grant.root && snapshot.ledger == grant.ledger,
            "payment root/ledger changed");
        let (used, snapshot_limit, burned) = snapshot.balance.expect("payment ledger available");
        assert!(!burned && used <= snapshot_limit);
        assert_eq!(snapshot_limit, limit);
    }
    let complete = quoted_base.checked_add(quoted_request).unwrap();
    assert!(first > 0 && amount > 0 && quoted_request > 0);
    assert_eq!(complete.checked_sub(first), Some(amount));
    assert_eq!(before.balance.unwrap().0.checked_sub(before_first.balance.unwrap().0), Some(first));
    assert_eq!(paid.checked_sub(before.balance.unwrap().0), Some(amount));
    assert_eq!(paid.checked_sub(before_first.balance.unwrap().0), Some(complete));
    assert_eq!(paid, total);

    let trace = resize.trace();
    let points = [Point::BeforeDebit, Point::BeforeManifest, Point::AfterManifest,
        Point::BeforeCollection, Point::AfterCollection, Point::BeforePeak,
        Point::AfterPeak, Point::CapacityRefused];
    assert!(!trace.overflow);
    assert_eq!(trace.len, points.len());
    assert!(trace.events[trace.len..].iter().all(Option::is_none));
    let initial = trace.events[0].unwrap();
    let passed = trace.events[6].unwrap();
    let refused = trace.events[7].unwrap();
    // Real setup delta, not a hypothetical continuation: config copy plus the
    // pending directory preparation. Directory creation/start never occurs.
    assert_eq!(initial.ledger, (paid.checked_add(622).unwrap(), limit, false));
    assert_eq!(initial.visits, 118_027_852);
    assert_eq!(passed.ledger.0.checked_sub(initial.ledger.0), Some(initial.visits));
    for (index, point) in points.into_iter().enumerate() {
        let event = trace.events[index].unwrap();
        assert_eq!(event.point, point);
        assert!(event.root == initial.root, "header budget root changed");
        assert!(event.same_root);
        assert!(event.same_original_as(&grant), "header lost grant source or ledger");
        assert_eq!(event.binding, None);
        // Census requests zero payload, so both actual resize calls preserve
        // existing charges. Refused second admission never resizes either.
        assert_eq!(event.payload, initial.payload);
        assert_eq!(event.charged, initial.charged);
        if index < 7 {
            assert_eq!(event.visits, initial.visits);
            assert_eq!(event.used, initial.used);
            assert!(event.used <= MAX_PROGRAM_BYTES);
            assert_eq!(event.ledger,
                (if index == 0 { initial.ledger.0 } else { passed.ledger.0 }, limit, false));
            let requested = match point {
                Point::BeforeManifest | Point::AfterManifest => initial.payload[0],
                Point::BeforeCollection | Point::AfterCollection => initial.payload[1],
                _ => initial.used,
            };
            assert_eq!(event.requested, requested);
        }
    }
    assert_eq!(refused.ledger, passed.ledger); // No second work debit.
    // The real constructor clones one owned budget handle after census.
    assert_eq!(refused.used.checked_sub(passed.used), Some(size_of::<OwnedBudget>()));
    assert!(refused.used <= MAX_PROGRAM_BYTES);
    let (layout_event, layout) = trace.collect_layout.expect("ordinary collect layout at refusal");
    assert_eq!(layout_event, points.len() - 1);
    assert!(layout.build > 0, "actual constructor closure has captures");
    type Collector = SourceCollector<BoundedCollection>;
    assert_eq!(layout.payload, size_of::<BoundedCollection>());
    assert_eq!(layout.optional_payload, size_of::<Option<BoundedCollection>>());
    assert_eq!(layout.payload_result, size_of::<Result<BoundedCollection, Error>>());
    assert_eq!(layout.collector, size_of::<Collector>());
    assert_eq!(layout.collector_result, size_of::<Result<Collector, Error>>());
    assert_eq!(layout.collector_string_result, size_of::<Result<Collector, String>>());
    // Actual overlap total, NOT manifest bytes, collection bytes, or a guessed
    // census local. The capacity-derived lower bound is not the requested
    // total. No upper bound is imposed on the initial-visits reservation:
    // reverse work is included and this reservation can exceed one trillion.
    let refusal_lower_bound = 2 * 4 * 291 * 151_936 * (8 + 3 * 16);
    assert!(refused.requested > MAX_PROGRAM_BYTES);
    assert!(refused.requested >= refusal_lower_bound);
    assert!(refused.visits >= 5_909_722_104_064 && refused.visits > limit);
    // Exact trace ends at CapacityRefused: no second debit/resize/peak, callback,
    // constructed collection, origin installation, or authenticated dispatch.
    eprintln!("Legacy Compact ordinary synthetic 24-layer 4+2: outward=Bounds \
        cap_bytes={} census_visits={} census_used={} census_total={} \
        census_work_before={} census_work_after={} ledger_limit={} \
        refused_visits={} refused_used={} refused_requested_bytes={} \
        capacity_refusal_lower_bound_bytes={}; \
        refused_requested_bytes_is_actual_total=true no_later_callback=true; \
        cfg_test_collect_type_sizes_bytes={layout:?}",
        MAX_PROGRAM_BYTES, initial.visits, initial.used, initial.requested,
        initial.ledger.0, passed.ledger.0, limit,
        refused.visits, refused.used, refused.requested, refusal_lower_bound);
}

#[test]
fn compact_qwen_pending_publisher_refuses_on_live_source_ledger() {
    use crate::replicated_decoder::program::source_entry::ingress::seal_resize_probe::{self, Point};
    use crate::replicated_decoder::source::Publisher;

    // Production prepare entry and operands, with only a passive ledger probe.
    // No backing is started and no checkpoint bytes enter this request.
    let experiment = effective_experiment();
    let directories = snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
    let probe = seal_resize_probe::arm_first_collect_layout();
    let result = Publisher::prepare_compact_source_request(
        &experiment, CONFIG, 4, 2, [2; 32], [3; 32],
    );
    assert!(matches!(result, Err(ref error) if error == "PUMA truncation rejected: Bounds"));
    assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(), directories);
    let trace = probe.trace();
    assert!(!trace.overflow);
    let [Some(census), Some(before_manifest), Some(after_manifest), Some(before_collection),
        Some(after_collection), Some(before_peak), Some(after_peak), Some(before_build),
        Some(refused)] = &trace.events[..trace.len] else {
        panic!("expected census followed by constructor work refusal, before build");
    };
    assert_eq!(
        [census.point, before_manifest.point, after_manifest.point, before_collection.point,
            after_collection.point, before_peak.point, after_peak.point, before_build.point,
            refused.point],
        [Point::BeforeDebit, Point::BeforeManifest, Point::AfterManifest, Point::BeforeCollection,
            Point::AfterCollection, Point::BeforePeak, Point::AfterPeak, Point::BeforeDebit,
            Point::DebitRefused],
    );
    assert_eq!(census.visits, 118_027_852);
    assert_eq!(after_peak.ledger.0.checked_sub(census.ledger.0), Some(census.visits));
    assert_eq!(before_build.ledger, after_peak.ledger);
    assert!(before_build.requested <= MAX_PROGRAM_BYTES);
    assert_eq!(refused.requested, before_build.requested);
    assert_eq!(refused.payload, before_build.payload);
    assert_eq!(refused.charged, before_build.charged);
    assert_eq!(refused.used, before_build.used);
    assert_eq!(refused.ledger, (before_build.ledger.0, before_build.ledger.1, true));
    let remaining = before_build.ledger.1.checked_sub(before_build.ledger.0).unwrap();
    let vocabulary_square = 256 * (151_936u64 + 1).pow(2);
    assert!(before_build.ledger.1 < source_policy::SOURCE_WORK);
    assert!(vocabulary_square > remaining);
    assert!(before_build.visits > vocabulary_square);
    assert_eq!(refused.visits, before_build.visits);
    assert!(trace.collect_layout.is_none());
    eprintln!(
        "Qwen 4+2 live compact prepare: requested_bytes={} cap_bytes={} \
        constructor_work={} ledger_limit={} remaining_work={} vocabulary_square={} \
        first_refusal=DebitRefused",
        before_build.requested, MAX_PROGRAM_BYTES, before_build.visits, before_build.ledger.1,
        remaining, vocabulary_square,
    );
}

#[test]
fn legacy_compact_qwen_24_layer_dense_constructor_operands_reveal_unforced_work_gate() {
    use crate::original_source::authenticated_entry_witness::{Event, Scope};
    use crate::replicated_decoder::program::source_entry::ingress::{
        collected_header_probe, seal_resize_probe::{self, Point},
    };
    use crate::replicated_decoder::source::Publisher;

    OBSERVATION.with_borrow(|slot| assert!(slot.is_none()));
    assert!(collected_header_probe::step().is_none());
    let experiment = effective_experiment();
    assert_eq!((experiment.len(), CONFIG.len()), (870, 557));
    let run = |candidate| {
        let directories = snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
        let headers = HEADER_FACTORIES.with(|n| n.get());
        let payment = Scope::start();
        let probe = seal_resize_probe::arm_first_collect_layout();
        let operands = Publisher::arm_dense_constructor_operands_for_test(candidate);
        let result = Publisher::prepare_compact_source_request(
            &experiment, CONFIG, 4, 2, [2; 32], [3; 32],
        );
        assert!(matches!(result, Err(ref error) if error == "PUMA truncation rejected: Bounds"));
        assert_eq!(HEADER_FACTORIES.with(|n| n.get()), headers + 1);
        assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(), directories);
        let grant = match payment.events().as_slice() {
            [Event::FinalDebit { after, .. }, Event::Grant { snapshot }] => {
                assert!(after == snapshot);
                *snapshot
            }
            _ => panic!("ordinary entry must retain exact final debit/grant"),
        };
        let trace = probe.trace();
        assert!(!trace.overflow);
        for event in trace.events[..trace.len].iter().flatten() {
            assert!(event.same_root && event.root == trace.events[0].unwrap().root);
            assert!(event.same_original_as(&grant), "real source/root/work ledger per run");
            assert_eq!(event.binding, None);
        }
        (operands.observation(), trace)
    };
    let (full, baseline) = run(false);
    let (candidate, trace) = run(true);
    let census = [Point::BeforeDebit, Point::BeforeManifest, Point::AfterManifest,
        Point::BeforeCollection, Point::AfterCollection, Point::BeforePeak, Point::AfterPeak];
    assert_eq!(baseline.len, 8);
    assert_eq!(baseline.events[7].unwrap().point, Point::CapacityRefused);
    // Source arithmetic below predicts the unique next gate BEFORE inspecting
    // its point: do not accept CapacityRefused as a fallback in this fixture.
    assert_eq!((candidate.records, candidate.width), (291, 151_936));
    assert_eq!(candidate.gamma_bytes, 353_707_008);
    assert_eq!(candidate.norm_block_bytes, 2_122_242_048);
    assert_eq!(candidate.candidate_gamma_bytes, 49 * 896 * 8);
    assert!(candidate.candidate_norm_block_bytes < 1_048_576);
    assert_eq!(candidate.delta, 4 * (
        candidate.gamma_bytes - candidate.candidate_gamma_bytes
        + candidate.norm_block_bytes - candidate.candidate_norm_block_bytes
    ));
    assert!(candidate.norm_tree_bytes > 0);
    assert_eq!(candidate.installed_manifest, full.installed_manifest);
    assert_eq!(candidate.installed_collection, full.installed_collection);
    assert_eq!(candidate.installed_initial_collection, full.installed_initial_collection);
    assert_eq!(candidate.visits, full.visits);
    assert_eq!(candidate.initial_visits, full.initial_visits);
    assert_eq!((candidate.count, candidate.max_id_bytes), (full.count, full.max_id_bytes));
    assert_eq!(candidate.reverse_work, full.reverse_work);
    let square_work = |n: usize| u64::try_from(n).unwrap().checked_add(1).unwrap()
        .checked_pow(2).unwrap().checked_mul(256).unwrap();
    let count_reserve = square_work(candidate.count);
    let square = square_work(candidate.width);
    assert_eq!(count_reserve, 118_026_496);
    assert_eq!(square, 5_909_722_104_064);
    assert_eq!(candidate.visits, count_reserve.checked_add(square).unwrap());
    let fixed = count_reserve.checked_add(candidate.reverse_work).unwrap();
    assert_eq!(candidate.initial_visits.checked_sub(square), Some(fixed));
    // Count reserve remains in the second debit; it is NOT the first census
    // debit, which additionally paid 2*count to capture the ID bound.
    let paid_census = count_reserve.checked_add(
        u64::try_from(candidate.count).unwrap().checked_mul(2).unwrap()).unwrap();
    assert_eq!(paid_census, 118_027_852);
    assert_eq!(trace.events[0].unwrap().visits, paid_census);
    assert_eq!(trace.events[6].unwrap().ledger.0.checked_sub(
        trace.events[0].unwrap().ledger.0), Some(paid_census));
    assert_eq!(candidate.installed_manifest.checked_sub(candidate.candidate_manifest), Some(candidate.delta));
    assert_eq!(candidate.installed_initial_collection.checked_sub(candidate.candidate_initial_collection),
        Some(candidate.delta));
    let old = baseline.events[7].unwrap();
    assert!(candidate.candidate_manifest >= old.payload[0]);
    assert!(candidate.candidate_initial_collection >= old.payload[1]);
    let combined_delta = candidate.delta.checked_mul(2).unwrap();
    let predicted = old.requested.checked_sub(combined_delta).unwrap();
    assert!(predicted <= MAX_PROGRAM_BYTES, "geometry bounds must pass actual capacity gate");
    let remaining_work = old.ledger.1.checked_sub(old.ledger.0).unwrap();
    assert!(candidate.initial_visits > remaining_work,
        "unchanged installed initial work must naturally refuse prepay");

    assert_eq!(trace.len, 9);
    assert!(trace.events[trace.len..].iter().all(Option::is_none));
    for (index, point) in census.into_iter().enumerate() {
        let full_event = baseline.events[index].unwrap();
        let event = trace.events[index].unwrap();
        assert_eq!(full_event.point, point);
        assert_eq!(event.point, point);
        assert_eq!(event.payload, full_event.payload);
        assert_eq!(event.charged, full_event.charged);
        assert_eq!(event.used, full_event.used);
        assert_eq!(event.requested, full_event.requested);
        assert_eq!(event.visits, full_event.visits);
        assert_eq!(event.ledger, full_event.ledger);
    }
    let before = trace.events[7].unwrap();
    let refused = trace.events[8].unwrap();
    assert_eq!(before.point, Point::BeforeDebit);
    assert_eq!(refused.point, Point::DebitRefused);
    assert_eq!(before.requested, predicted);
    assert_eq!(refused.requested, predicted);
    assert_eq!(before.used, old.used);
    assert_eq!(before.ledger, old.ledger);
    let original_remaining_work = before.ledger.1.checked_sub(before.ledger.0).unwrap();
    assert_eq!(original_remaining_work, remaining_work);
    let conditional_headroom = original_remaining_work.checked_sub(fixed).unwrap();
    assert!(conditional_headroom > 0);
    assert_eq!(conditional_headroom.checked_add(fixed), Some(original_remaining_work));
    assert!(square > conditional_headroom);
    assert_eq!(candidate.initial_visits.checked_sub(original_remaining_work),
        square.checked_sub(conditional_headroom));
    // Scalar ceiling only if the width-square term were replaced while fixed
    // count reserve + reverse work stayed unchanged. Not available funding,
    // an installed tariff, or permission to reduce the real initial_visits.
    assert_eq!(before.visits, candidate.initial_visits);
    assert_eq!(refused.visits, candidate.initial_visits);
    assert_eq!(refused.payload, old.payload);
    assert_eq!(refused.charged, old.charged);
    assert_eq!(refused.used, old.used);
    // prepay_primitive_work burns before checked accumulation; failed work
    // preserves used/limit, burns the genuine ledger, and never reaches resize.
    assert_eq!(refused.ledger, (before.ledger.0, before.ledger.1, true));
    assert!(trace.collect_layout.is_none()); // recorder is capacity-refusal-only
    assert!(baseline.collect_layout.is_some());
    eprintln!("Legacy Compact dense constructor operands: manifest_delta={} \
        initial_collection_delta={} combined_delta={} predicted_requested_bytes={} \
        cap_bytes={} candidate_gamma_bytes={} candidate_norm_block_bytes={} \
        unchanged_initial_visits={} remaining_work={} \
        paid_census={} count={} max_id_bytes={} count_reserve={} width_square={} \
        reverse_work={} fixed_work={} conditional_headroom={} \
        natural_gate=DebitRefused no_second_admission_resize_build_start=true; \
        under_reserved_builder_guarded=true not_a_live_grow_certificate=true",
        candidate.delta, candidate.delta, combined_delta, predicted,
        MAX_PROGRAM_BYTES, candidate.candidate_gamma_bytes, candidate.candidate_norm_block_bytes,
        candidate.initial_visits, remaining_work,
        paid_census, candidate.count, candidate.max_id_bytes, count_reserve, square,
        candidate.reverse_work, fixed, conditional_headroom);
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
    use crate::original_source::authenticated_entry_witness::{Event, Scope};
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
    let witness = Scope::start();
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
    let events = witness.events();
    let (before_first, before, after, first, quoted_base, quoted_request, amount, total, grant) =
        match events.as_slice() {
            [Event::FinalDebit { before_first, before, after, first, quoted_base,
                quoted_request, amount, total }, Event::Grant { snapshot }] =>
                (*before_first, *before, *after, *first, *quoted_base,
                    *quoted_request, *amount, *total, *snapshot),
            // Exact chronology excludes Installed, entry and inner dispatch.
            // Never print events: their integer root/ledger identities are private.
            _ => panic!("expected exact final debit and grant before construct"),
        };
    assert!(after == grant, "grant must preserve final debit root/ledger/balance");
    let (paid, limit, burned) = after.balance.expect("final debit ledger available");
    assert!(!burned && paid <= limit);
    for snapshot in [before_first, before, grant] {
        assert!(snapshot.root == after.root && snapshot.ledger == after.ledger,
            "payment root/ledger changed");
        let (used, snapshot_limit, burned) = snapshot.balance.expect("payment ledger available");
        assert!(!burned && used <= snapshot_limit);
        assert_eq!(snapshot_limit, limit);
    }
    let initial = before_first.balance.unwrap().0;
    let before_used = before.balance.unwrap().0;
    let complete = quoted_base.checked_add(quoted_request).unwrap();
    assert!(first > 0 && amount > 0 && quoted_request > 0);
    assert_eq!(complete.checked_sub(first), Some(amount));
    assert_eq!(before_used.checked_sub(initial), Some(first));
    assert_eq!(paid.checked_sub(before_used), Some(amount));
    assert_eq!(paid.checked_sub(initial), Some(complete));
    assert_eq!(paid, total);
    // Scalar continuation arithmetic only. The stop precedes construct, so no
    // publisher balance P, actual census, or successful continuation is observed.
    // compact_publisher::construct selects prepare_compact OR begin.
    // source_entry_ingress defers directory creation for prepare_compact, then
    // calls OwnedSnapshotDirectory::prepare; begin instead calls create eagerly.
    // prepare_mode and create each debit 64, on mutually exclusive branches:
    // conditional next work is CONFIG.len() + 1 + 64 for either, never both.
    // compact_constructor_census charges 256*(operations+1)^2 + 2*operations.
    // Conditional 678-operation geometry gives 118_027_852, not an observed plan.
    let operations = 678u64;
    let census = operations.checked_add(1).unwrap().checked_pow(2).unwrap()
        .checked_mul(256).unwrap().checked_add(operations.checked_mul(2).unwrap()).unwrap();
    assert_eq!(census, 118_027_852);
    let next = u64::try_from(CONFIG.len()).unwrap()
        .checked_add(1).unwrap().checked_add(64).unwrap();
    assert_eq!(next, 622);
    let configured_base_limit = source_policy::SOURCE_WORK;
    let after_next = paid.checked_add(next).unwrap();
    let next_ledger_margin = i128::from(limit) - i128::from(after_next);
    let next_base_margin = i128::from(configured_base_limit) - i128::from(after_next);
    let cumulative = after_next.checked_add(census).unwrap();
    let ledger_margin = i128::from(limit) - i128::from(cumulative);
    let base_margin = i128::from(configured_base_limit) - i128::from(cumulative);
    eprintln!("Legacy Compact conditional arithmetic only: paid_at_quote={paid} \
        actual_ledger_limit={limit} configured_base_limit={configured_base_limit} \
        next_work={next} census_work={census} conditional_after_next={after_next} \
        conditional_next_ledger_margin={next_ledger_margin} \
        conditional_next_base_margin={next_base_margin} \
        conditional_cumulative_work={cumulative} conditional_ledger_margin={ledger_margin} \
        conditional_base_margin={base_margin}; publisher_balance=unobserved \
        construct=unobserved continuation=unobserved");
    eprintln!("Legacy Compact synthetic Qwen 24-layer 4+2: {verdict} \
        used_after_controller_and_imports={after_imports} used_bytes={used} \
        replaced_boot_payload={replaced} working_charge_bytes={working} phase_bytes={phase} \
        cap_bytes=67108864 signed_cap_slack={slack}; actual_cache_binding=false; \
        construct=unobserved; no later geometry or production authorization");
    assert!(admitted, "pinned fixture requires real admit_peak pass and typed safety stop");
}
