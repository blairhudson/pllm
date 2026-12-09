use super::super::super::super::super::super::super::tests::{leave_reader_work, pay_sibling};
use super::super::super::super::super::super::{join_layer, MAX_PROGRAM_BYTES};
use super::super::super::super::tests::{
    accepted_norm, identity_codes, seal_distinct_norm_fixture, used,
};
use super::*;
use serde_json::json;

// python -m benchmarks.research.maverick_rotary_fixture_oracle
const EXPECTED: ScoreWords = [
    [
        0xc350, 0xc299, 0xc310, 0xc33c, 0xc299, 0xc34e, 0xc243, 0xc2f2, 0xc297, 0xc310, 0xc31e,
        0xc254, 0xc33c, 0xc29a, 0xc350, 0xc1d3, 0xc2a5, 0xc243, 0xc2f2, 0xc29a, 0xc312, 0xc312,
        0xc211, 0xc31c, 0xc251, 0xc33c, 0xc29b, 0xc34d, 0xc1f5, 0xc298, 0xc1d3, 0xc2a4, 0xc245,
        0xc2f3, 0xc299, 0xc310,
    ],
    [
        0xc219, 0xc2c2, 0xc0a5, 0xc1dd, 0xc272, 0xc212, 0xc2da, 0xc1d1, 0xc2c3, 0xc099, 0xc164,
        0xc22e, 0xc1df, 0xc273, 0xc218, 0xc2e1, 0xc23e, 0xc2da, 0xc1ce, 0xc2c0, 0xc09c, 0xc138,
        0xc201, 0xc14c, 0xc22d, 0xc1db, 0xc275, 0xc218, 0xc2c0, 0xc218, 0xc2e1, 0xc23b, 0xc2da,
        0xc1d1, 0xc2bf, 0xc0a9,
    ],
];

#[test]
fn sealed_causal_scores_match_every_word_and_withhold_output_on_late_failures() {
    let (host, ordinals) = seal_distinct_norm_fixture(true);
    let norm = accepted_norm(&host);
    let catalog = join_layer(norm.reader(), [2; 32], 0, &ordinals[..7]).unwrap();
    let sources = [0, 1, 2].map(|i| catalog.fp8_projection(ordinals[i]).unwrap());
    let origins = sources.each_ref().map(|source| source.tile_pin(0, 0));
    let permutation = std::array::from_fn(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&permutation, &ones);
    let pins = codes.pins().unwrap();
    let admit = || {
        ScoreRequest::admit(
            sources.each_ref(),
            origins,
            pins,
            codes,
            &norm,
            RotarySpec::generated_prefill(),
        )
    };
    let baseline = used(&host.0);

    for fault in [ReplyFault::Original, ReplyFault::Auxiliary] {
        let mut request = admit().unwrap();
        assert_eq!(request.rotary.prefix.horizon.limit, 128);
        request.rotary.prefix.final_fault = Some(fault);
        assert!(matches!(
            request.run(),
            Err(PairError::Capsule(CapsuleError::Rejected))
        ));
        assert_eq!(used(&host.0), baseline);
    }
    let mut request = admit().unwrap();
    request.bad_last_query = true;
    assert!(matches!(
        request.run(),
        Err(PairError::Capsule(CapsuleError::Field))
    ));
    assert_eq!(used(&host.0), baseline);

    let output = admit().unwrap().run().unwrap();
    assert!(std::ptr::eq(output.binding.reader, norm.reader()));
    assert_eq!(output.binding.alpha_bits, 0x3db504f3);
    assert_eq!(*output.words, EXPECTED);
    assert_eq!(output.words.as_flattened().len(), 72);
    assert_eq!(output.words.as_flattened().len() * WIDTH, 9_216);
    assert_eq!(
        used(&host.0),
        baseline
            + size_of::<ScoreWords>()
            + size_of::<ScoreBinding<'_>>()
            + size_of::<OwnedExternalCharge>(),
    );
    drop(output);
    assert_eq!(used(&host.0), baseline);
}

#[test]
fn sealed_causal_score_admission_refuses_one_byte_or_one_work_unit_short() {
    let (host, ordinals) = seal_distinct_norm_fixture(true);
    let norm = accepted_norm(&host);
    let reader = norm.reader();
    let catalog = join_layer(reader, [2; 32], 0, &ordinals[..7]).unwrap();
    let sources = [0, 1, 2].map(|i| catalog.fp8_projection(ordinals[i]).unwrap());
    let origins = sources.each_ref().map(|source| source.tile_pin(0, 0));
    let permutation = std::array::from_fn(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&permutation, &ones);
    let pins = codes.pins().unwrap();
    let admit = || {
        ScoreRequest::admit(
            sources.each_ref(),
            origins,
            pins,
            codes,
            &norm,
            RotarySpec::generated_prefill(),
        )
    };
    let baseline = used(&host.0);
    let (blocker, work) = {
        let inspection = reader.inspect_idle().unwrap();
        let parts = inspection.parts();
        let graph = &parts.final_custody.original.plan().prefill;
        let (work, rows) = score_quote(graph.operations.len(), graph.state_outputs.len()).unwrap();
        let numeric_work = 2
            * (1..=8)
                .map(|count| score_row_bf16_work(count, 128).unwrap())
                .sum::<usize>();
        assert_eq!(2 * rows.iter().sum::<usize>(), numeric_work);
        assert!(work > (numeric_work + RSQRT_WORK) as u64);
        let pad = MAX_PROGRAM_BYTES + 1
            - baseline
            - SCORE_SCRATCH_BYTES
            - 2 * size_of::<OwnedExternalCharge>();
        (parts.final_custody.root.charge_external(pad).unwrap(), work)
    };
    assert!(matches!(admit(), Err(PairError::Source(Error::Bounds))));
    drop(blocker);
    assert_eq!(used(&host.0), baseline);
    let sibling = leave_reader_work(&host.0, work, true);
    assert!(matches!(admit(), Err(PairError::Source(Error::Bounds))));
    assert!(pay_sibling(&host.0, &sibling, 0).is_err());
    drop(sibling);
    assert_eq!(used(&host.0), baseline);
}

#[test]
fn sealed_causal_scores_reject_substituted_source_mapping() {
    let (host, ordinals) = seal_distinct_norm_fixture(true);
    let norm = accepted_norm(&host);
    let reader = norm.reader();
    let catalog = join_layer(reader, [2; 32], 0, &ordinals[..7]).unwrap();
    let sources = [0, 1, 2].map(|i| catalog.fp8_projection(ordinals[i]).unwrap());
    let sources = sources.each_ref().map(|source| &source.0);
    let inspection = reader.inspect_idle().unwrap();
    let parts = inspection.parts();
    let graph = &parts.final_custody.original.plan().prefill;
    let indices = operation_indices(
        &graph.operations,
        bind_heads(&graph.operations, sources).unwrap().rotary,
    )
    .unwrap();
    let check = |graph: &DecoderGraph| {
        bind_scores(reader, graph, indices.map(|i| &graph.operations[i])).map(|_| ())
    };
    assert!(check(graph).is_ok());

    let index = |operator, kind| {
        graph
            .operations
            .iter()
            .position(|op| op.operator == operator && op.state_kind == kind)
            .unwrap()
    };
    let append = index(ModelOperator::KvCacheAppend, Some(StateKind::Key));
    let suffix = index(ModelOperator::CacheSuffix, Some(StateKind::Key));
    let value = index(ModelOperator::CacheSuffix, Some(StateKind::Value));
    let scores = index(ModelOperator::AttentionScores, None);
    let scale = index(ModelOperator::AttentionScale, None);
    let mask = index(ModelOperator::CausalMask, None);
    for (op, slot, producer) in [
        (append, 0, graph.operations[indices[0]].id.as_str()),
        (append, 1, "input.tokens"),
        (append, 2, "input.sequence_lengths"),
        (suffix, 0, graph.operations[value].inputs[0].as_str()),
        (suffix, 3, "input.attention_mask"),
        (scores, 0, graph.operations[indices[1]].id.as_str()),
        (scores, 1, graph.operations[value].id.as_str()),
        (scale, 0, graph.operations[suffix].id.as_str()),
        (mask, 1, "input.tokens"),
    ] {
        let mut different = graph.clone();
        different.operations[op].inputs[slot] = producer.into();
        assert!(
            matches!(check(&different), Err(Error::Binding)),
            "edge {op}:{slot}"
        );
    }
    for (op, attribute, substitute) in [
        (append, "mode", json!("append")),
        (append, "state", json!("state.layer.0.value")),
        (append, "state_capacity", json!(8)),
        (
            append,
            "attention_domain",
            json!({"layout": STATE_LAYOUT, "maximum_sequence": 8, "includes_current": false}),
        ),
        (suffix, "axis", json!(1)),
        (suffix, "semantics", json!("sliding_window")),
        (suffix, "maximum_sequence", json!(9)),
        (scores, "group_size", json!(1)),
        (scale, "head_dim", json!(64)),
        (mask, "window", json!(4)),
    ] {
        let mut different = graph.clone();
        different.operations[op].attributes[attribute] = substitute;
        assert!(
            matches!(check(&different), Err(Error::Binding)),
            "attribute {attribute}"
        );
    }
    let mut different = graph.clone();
    different.operations[mask].output_shape[3] -= 1;
    assert!(matches!(check(&different), Err(Error::Binding)));
    let mut different = graph.clone();
    different
        .state_outputs
        .iter_mut()
        .find(|state| state.kind == StateKind::Key)
        .unwrap()
        .maximum_sequence -= 1;
    assert!(matches!(check(&different), Err(Error::Binding)));
}
