use super::*;
use pllm_garble::shared_allocation::OwnedBudget;

fn exercise_append_prefill(mismatch: bool) {
    // Reuse the genuine native ingress/attempt fixture. This sponsors test
    // construction only; it does not price or enter the staged append route.
    let budget = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let baseline = budget.budget().used_bytes();
    let (admission, prepared) = stage_s_pre_cover_fixture(&budget);
    let limits = Limits {
        expansion: DecoderExpansionBudget {
            max_layers: 8, max_feature_width: 128, max_attention_heads: 8,
            max_vocabulary: 128, max_tensor_elements: 32768,
        },
        factory: ConfigLowererLimits {
            max_operations_per_phase: 256, max_string_bytes: 1024,
            max_attribute_nodes: 32768, max_retained_strings: 1 << 20,
            max_factory_bytes: 64 << 20,
        },
        max_work: BOOTSTRAP_SOURCE_WORK,
        max_working_payload: MAX_ALLOCATION_BYTES,
    };
    let request = source_work::RequestSourceLimits {
        epochs: admission.workload.max_new_tokens,
        control_bytes: request_source_control_bytes().unwrap(),
        blocks_per_record: 4096,
        blocks_total: 21845,
        source_domain_bytes: b"pllm.replicated-decoder.source-descriptors.v1".len() as u64,
        row_energy_domain_bytes: b"public-row-l1-energy/v1".len() as u64,
        norm_domain_bytes: b"pllm.replicated-decoder.public-source-block-norms.v1".len() as u64,
        combined_domain_bytes: b"pllm.replicated-decoder.norm-certified-source.v1".len() as u64,
    };
    let bytes = admission.request_bootstrap_bytes_bounded(&prepared, limits, request).unwrap();
    let mut working = budget.charge_external(bytes).unwrap();
    let mut cover = admission.reserve_request_cover_bounded(&prepared, &mut working).unwrap();
    let EarlyRequestQuote { quote: RequestSourceQuote { mut quote, .. }, cover: _cover } = admission
        .quote_prepared_request_bounded(prepared, working, limits, request, &mut cover)
        .unwrap();
    let expected = quote.prepared.request.unwrap().work.operations_per_epoch;
    let grant = quote.request.as_mut().unwrap();
    assert_eq!(grant.operations_per_epoch, expected);
    if mismatch {
        // Corrupt only the real grant's count. Keep prepared metadata, factory
        // input, and attempt unchanged so second quote and census can succeed.
        grant.operations_per_epoch = expected.checked_add(1).unwrap();
    }

    let before = stage_s_test_ledger(&admission);
    let factories = FACTORIES.with(|n| n.get());
    let installs = STAGE_S_INSTALL_EMISSIONS.with(|n| n.get());
    let result = quote.construct_append_prefill_for_test();
    assert_eq!(FACTORIES.with(|n| n.get()), factories + 1);
    assert_eq!(STAGE_S_INSTALL_EMISSIONS.with(|n| n.get()), installs + usize::from(!mismatch));
    assert_eq!(stage_s_test_ledger(&admission), (before.0, before.1, before.2, mismatch));

    if mismatch {
        assert!(matches!(result, Err(Error::Quote)));
        assert!(admission.root.payload().configured.get().is_none());
    } else {
        let original = result.unwrap();
        let grant = original.request.as_ref().unwrap();
        assert!(Arc::ptr_eq(&admission.root, &original.inner));
        assert!(Arc::ptr_eq(&admission.root, &grant.root));
        assert_eq!(grant.operations_per_epoch, expected);
        assert_eq!(u64::try_from(original.plan().prefill.operations.len()).unwrap(), expected);
    }
    drop(cover);
    drop(admission);
    assert_eq!(budget.budget().used_bytes(), baseline);
}

#[test]
fn append_prefill_equal_count_installs() {
    exercise_append_prefill(false);
}

#[test]
fn append_prefill_mismatched_grant_refuses_before_install() {
    exercise_append_prefill(true);
}
