use super::*;

fn qwen() -> Value {
    json!({"model_type":"qwen2", "hidden_size":896, "intermediate_size":4864,
        "num_hidden_layers":24,"num_attention_heads":14,"num_key_value_heads":2,
        "vocab_size":151936,"max_position_embeddings":32768,"hidden_act":"silu",
        "rms_norm_eps":0.000001,"rope_theta":1000000.0,"tie_word_embeddings":true,
        "attention_dropout":0.0,"use_cache":true,"use_sliding_window":false})
}

#[test]
fn decoder_source_geometry_admits_complete_qwen_without_tensor_payloads() {
    let config = canonical_bytes(&qwen());
    assert!(preflight_source(&config, 1, 1, DENSE_ROPE_NUMERIC).is_err());
    for (rows, outputs) in [(1, 1), (2, 2)] {
        let a = preflight_source_with_capacity(
            &config,
            rows,
            outputs,
            DENSE_ROPE_NUMERIC,
            Capacity::Decoder,
        )
        .unwrap();
        assert_eq!(a.capacity, Capacity::Decoder);
        assert_eq!(a.plan.prefill.operations.len(), 678);
        assert_eq!(a.source_shapes.len(), 290);
        assert_eq!(a.source_shapes["model.embed_tokens.weight"], [151936, 896]);
        assert_eq!(a.source_q12_value_bytes, 3_952_262_144);
        assert_eq!(a.source_float32_bytes, 1_976_131_072);
        assert_eq!(a.source_disk_bytes, 3_973_580_800);
        assert!(a.source_minimum_owner_bytes < 8 << 20);
        assert!(a.phase_admission.ingestion_peak_bound <= 64 << 20);
        assert!(a.phase_admission.compile_prepare_peak_bound <= 64 << 20);
    }
    assert!(
        preflight_source_with_capacity(&config, 64, 8, DENSE_ROPE_NUMERIC, Capacity::Decoder)
            .is_err()
    );
}

#[test]
fn exact_energy_full_geometry_quote_only() {
    use crate::fss_decoder::transport::{
        quote_fixed_windows, MATERIAL_WINDOW_BYTES, MATERIAL_WINDOW_RECORDS,
    };
    use pllm_garble::fusefss_backend::wire::ImportGuard;

    let config = canonical_bytes(&qwen());
    // The candidate binds a separate numeric identity in test-only lowering.
    // Only the existing SDK profile can price its unchanged source layout.
    assert!(preflight_source_with_capacity(
        &config, 1, 2, GENERATED_EXACT_ENERGY_NUMERIC, Capacity::Decoder,
    )
    .is_err());
    let source = preflight_source_with_capacity(
        &config, 1, 2, DENSE_ROPE_CHECKED_NUMERIC, Capacity::Decoder,
    )
    .unwrap();
    let phases = sequence(1, 2).unwrap();
    assert_eq!((source.width, source.vocabulary), (896, 151_936));
    assert_eq!((phases.padded_rows(), source.maximum_sequence), (2, 2));
    assert_eq!(
        [phases.active_rows(0), phases.active_rows(1)],
        [Some(1), Some(2)]
    );
    let rms_sites = source
        .plan
        .prefill
        .operations
        .iter()
        .filter(|op| op.operator == Op::RmsNorm)
        .count();
    let rms_visits = rms_sites * phases.padded_rows() * phases.outputs();
    assert_eq!((rms_sites, rms_visits), (49, 196));
    let source_disk = 3 * source.source_disk_bytes;
    assert_eq!(source_disk, 11_920_742_400);

    // Whole-request file rounding. Geometry alone cannot select a tier.
    let at_limit = ImportGuard::indexed_file_resources(1 << 25).unwrap();
    assert_eq!(at_limit.disk_bytes, 33 * (1 << 26));
    assert!(ImportGuard::indexed_file_resources((1 << 25) + 1).is_err());

    let phase = source.phase_admission;
    assert!(phase.ingestion_peak_bound <= 64 << 20);
    assert!(phase.compile_prepare_peak_bound <= 64 << 20);
    let (batch, receive) = quote_fixed_windows();
    assert_eq!((MATERIAL_WINDOW_RECORDS, MATERIAL_WINDOW_BYTES), (8, 64 << 10));
    let windows = batch.native_reservation_bytes() + batch.python_overlap_bytes()
        + 2 * receive.native_reservation_bytes();
    let remaining_wavefront_budget = (64 << 20) - windows;
    println!(
        "profile={GENERATED_EXACT_ENERGY_NUMERIC} scope=geometry-only tensor-v1 batch-v1 \
         rms_visits={rms_visits} source_disk_three_owners={source_disk} \
         source_ingestion_peak={} source_compile_prepare_peak={} \
         fixed_window_charge={windows} remaining_wavefront_budget={remaining_wavefront_budget} \
         missing=source_bound_affine_and_producer_ledger execution_admitted=false",
        phase.ingestion_peak_bound, phase.compile_prepare_peak_bound
    );
}

#[test]
fn decoder_geometry_rejects_unbounded_sources_before_graph_expansion() {
    for (field, value) in [
        ("num_hidden_layers", 1000000u64),
        ("vocab_size", u64::MAX),
        ("hidden_size", 1 << 31),
        ("intermediate_size", 1 << 32),
    ] {
        let mut config = qwen();
        config[field] = json!(value);
        let error = preflight_source_with_capacity(
            &canonical_bytes(&config),
            1,
            1,
            DENSE_ROPE_NUMERIC,
            Capacity::Decoder,
        )
        .err()
        .unwrap();
        assert!(error.contains("expansion"), "{error}");
    }
}
