use super::super::super::super::super::super::super::tests::{leave_reader_work, pay_sibling};
use super::super::super::super::super::super::tests::{oracle_bf16, oracle_q8};
use super::super::super::super::super::super::{join_layer, MAX_PROGRAM_BYTES};
use super::super::super::super::tests::{
    accepted_norm, fixture_norm_words, identity_codes, q8_word, seal_distinct_norm_fixture, used,
};
use super::*;
use serde_json::json;

#[path = "maverick_o_numeric_tests.rs"]
mod o_numeric;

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

const EXPECTED_PROBABILITIES: ScoreWords = [
    [
        0x3f80, 0x3f80, 0x0ec4, 0x0000, 0x3f80, 0x0000, 0x3f80, 0x0b5a, 0x2c2a, 0x0000, 0x0000,
        0x3f80, 0x0000, 0x2e26, 0x0000, 0x3f80, 0x1703, 0x2f53, 0x0000, 0x1afa, 0x0000, 0x0000,
        0x3f80, 0x0000, 0x33f2, 0x0000, 0x21b4, 0x0000, 0x3c66, 0x1ba7, 0x3f7c, 0x1754, 0x2efc,
        0x0000, 0x1b4b, 0x0000,
    ],
    [
        0x3f80, 0x0001, 0x3f80, 0x3f80, 0x27be, 0x3913, 0x0000, 0x3014, 0x0001, 0x3f80, 0x3f80,
        0x2a5f, 0x35a2, 0x1df1, 0x2e55, 0x0000, 0x20b6, 0x0000, 0x306c, 0x0003, 0x3f80, 0x3f47,
        0x3050, 0x3e64, 0x2864, 0x33d5, 0x1b69, 0x2c29, 0x0004, 0x27de, 0x0000, 0x2190, 0x0000,
        0x3074, 0x0007, 0x3f80,
    ],
];

fn digest<const HEADS: usize>(words: &HeadWords<HEADS>) -> String {
    let mut hash = Sha256::new();
    for word in words.iter().flatten().flatten() {
        hash.update(word.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

#[test]
fn sealed_causal_scores_match_every_word_and_move_verified_v() {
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
        ContextRequest::admit(
            sources.each_ref(),
            origins,
            pins,
            codes,
            &norm,
            RotarySpec::generated_prefill(),
        )
    };
    let baseline = used(&host.0);

    let mut request = admit().unwrap().score;
    request.bad_last_query = true;
    assert!(matches!(
        request.run(),
        Err(PairError::Capsule(CapsuleError::Field))
    ));
    assert_eq!(used(&host.0), baseline);

    let output = admit().unwrap().score.run().unwrap();
    assert!(std::ptr::eq(output.binding.reader, norm.reader()));
    assert_eq!(output.binding.alpha_bits, 0x3db504f3);
    assert_eq!(*output.words, EXPECTED);
    assert_eq!(output.words.as_flattened().len(), 72);
    assert_eq!(output.words.as_flattened().len() * WIDTH, 9_216);
    assert_eq!(
        digest(std::array::from_ref(&*output.value)),
        "334f7ae44c7f889047dd0249ecf9e926b9de810c02cc656a2f004fbf1f9de2aa"
    );
    assert_eq!(
        used(&host.0),
        baseline
            + size_of::<ScoreWords>()
            + size_of::<HeadWords<KV_HEADS>>()
            + size_of::<ScoreBinding<'_>>()
            + size_of::<OwnedExternalCharge>(),
    );
    drop(output);
    assert_eq!(used(&host.0), baseline);
}

#[test]
fn sealed_context_matches_every_word_and_withholds_context_on_late_failures() {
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
        ContextRequest::admit(
            sources.each_ref(),
            origins,
            pins,
            codes,
            &norm,
            RotarySpec::generated_prefill(),
        )
    };
    let baseline = used(&host.0);
    let [q, k, _] = sources.each_ref();
    let (foreign, foreign_ordinals) = seal_distinct_norm_fixture(true);
    let foreign_norm = accepted_norm(&foreign);
    let foreign_catalog =
        join_layer(foreign_norm.reader(), [2; 32], 0, &foreign_ordinals[..7]).unwrap();
    let foreign_v = foreign_catalog.fp8_projection(foreign_ordinals[2]).unwrap();
    assert_eq!(foreign_v.tile_pin(0, 0), origins[2]);
    for (value, origin) in [(k, origins[1]), (&foreign_v, origins[2])] {
        assert!(matches!(
            ContextRequest::admit(
                [q, k, value],
                [origins[0], origins[1], origin],
                pins,
                codes,
                &norm,
                RotarySpec::generated_prefill(),
            ),
            Err(PairError::Source(Error::Binding))
        ));
        assert_eq!(used(&host.0), baseline);
    }
    for fault in [ReplyFault::Original, ReplyFault::Auxiliary] {
        let mut request = admit().unwrap();
        let horizon = &request.score.rotary.prefix.horizon;
        assert_eq!((horizon.next, horizon.limit), (0, 128));
        request.score.rotary.prefix.final_fault = Some(fault);
        assert!(matches!(
            request.run(),
            Err(PairError::Capsule(CapsuleError::Rejected))
        ));
        assert_eq!(used(&host.0), baseline);
    }
    for fault in [ArithmeticFault::Softmax, ArithmeticFault::Context] {
        let mut request = admit().unwrap();
        request.fault = Some(fault);
        assert!(matches!(
            request.run(),
            Err(PairError::Capsule(CapsuleError::Field))
        ));
        assert_eq!(used(&host.0), baseline);
    }

    let request = admit().unwrap();
    // Leave exactly zero reader work after full admission: execution and
    // retirement must never read source, issue O, or debit the reader again.
    let sibling = leave_reader_work(&host.0, 0, false);
    let charged = used(&host.0);
    let retired = request.score.charge.charged_bytes()
        + request.score.rotary._scratch.charged_bytes()
        + request.score.rotary.prefix.charge.charged_bytes()
        + request.charge.payload_bytes();
    let output = request.run().unwrap();
    assert_eq!(*output.probabilities, EXPECTED_PROBABILITIES);
    assert_eq!(output.probabilities.as_flattened().len(), 72);
    assert_eq!(output.words.iter().flatten().flatten().count(), 2_048);
    assert_eq!(
        digest(&output.words),
        "c080fc430a5c74fad2e781b7fc00d81d9a372de1d7b53a1de333b89404364258"
    );
    assert_eq!(
        used(&host.0),
        charged - retired + size_of::<HeadWords<Q_HEADS>>() + size_of::<ScoreWords>(),
    );
    assert!(pay_sibling(&host.0, &sibling, 0).is_ok());
    assert!(pay_sibling(&host.0, &sibling, 1).is_err());
    drop((output, sibling));
    assert_eq!(used(&host.0), baseline);
}

#[test]
fn sealed_attention_admission_needs_exact_bytes_and_work_before_projection() {
    for short in [false, true] {
        let (host, ordinals) = seal_distinct_norm_fixture(true);
        let norm = accepted_norm(&host);
        let reader = norm.reader();
        let catalog = join_layer(reader, [2; 32], 0, &ordinals[..7]).unwrap();
        let sources = [0, 1, 2].map(|i| catalog.fp8_projection(ordinals[i]).unwrap());
        let sources = sources.each_ref().map(|source| &source.0);
        let baseline = used(&host.0);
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
        let context = context_quote(graph).unwrap();
        let context_kernel_work = 2
            * (1..=8)
                .map(|count| {
                    softmax_row_bf16_work(count).unwrap()
                        + context_row_bf16_work(count, 128).unwrap()
                })
                .sum::<usize>();
        assert_eq!(
            2 * context
                .rows
                .iter()
                .map(|row| row.softmax + row.context)
                .sum::<usize>(),
            context_kernel_work,
        );
        assert!(context.work > context_kernel_work as u64);
        assert_eq!(
            context.scratch_words,
            softmax_row_bf16_scratch_words(8).unwrap()
        );
        let scratch_bytes =
            SCORE_SCRATCH_BYTES + context.bytes + 2 * size_of::<OwnedExternalCharge>();
        let pad = MAX_PROGRAM_BYTES + usize::from(short)
            - baseline
            - scratch_bytes
            - size_of::<OwnedExternalCharge>();
        let blocker = parts.final_custody.root.charge_external(pad).unwrap();
        drop(inspection);
        let admission = admit_attention(reader, sources);
        if short {
            assert!(matches!(admission, Err(Error::Bounds)));
        } else {
            assert!(admission.is_ok());
            assert_eq!(used(&host.0), MAX_PROGRAM_BYTES);
        }
        drop((admission, blocker));
        assert_eq!(used(&host.0), baseline);

        let sibling = leave_reader_work(&host.0, work + context.work, short);
        let admission = admit_attention(reader, sources);
        if short {
            assert!(matches!(admission, Err(Error::Bounds)));
            assert!(pay_sibling(&host.0, &sibling, 0).is_err());
        } else {
            assert!(admission.is_ok());
            assert!(pay_sibling(&host.0, &sibling, 0).is_ok());
            assert!(pay_sibling(&host.0, &sibling, 1).is_err());
        }
        drop((admission, sibling));
        assert_eq!(used(&host.0), baseline);
    }
}

#[test]
fn sealed_attention_rejects_substituted_source_edges_state_and_geometry() {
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
        let heads = bind_heads(&graph.operations, sources)?;
        let (_, mask) = bind_scores(reader, graph, heads.rotary, sources[2].operation)?;
        bind_context(graph, mask, heads.value).map(|_| ())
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
    let value_reshape = graph
        .operations
        .iter()
        .position(|op| std::ptr::eq(op, bind_heads(&graph.operations, sources).unwrap().value))
        .unwrap();
    let value_append = index(ModelOperator::KvCacheAppend, Some(StateKind::Value));
    let value = index(ModelOperator::CacheSuffix, Some(StateKind::Value));
    let scores = index(ModelOperator::AttentionScores, None);
    let scale = index(ModelOperator::AttentionScale, None);
    let mask = index(ModelOperator::CausalMask, None);
    let probabilities = index(ModelOperator::Softmax, None);
    let context = index(ModelOperator::AttentionValues, None);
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
        (
            value_reshape,
            0,
            graph.operations[sources[1].operation].id.as_str(),
        ),
        (value_append, 0, graph.operations[indices[1]].id.as_str()),
        (value_append, 1, "input.tokens"),
        (value_append, 2, "input.sequence_lengths"),
        (value, 0, graph.operations[append].id.as_str()),
        (value, 3, "input.attention_mask"),
        (probabilities, 0, graph.operations[scale].id.as_str()),
        (context, 0, graph.operations[mask].id.as_str()),
        (context, 1, graph.operations[suffix].id.as_str()),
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
        (value_reshape, "layout", json!("batch_sequence_hidden")),
        (value_append, "state", json!("state.layer.0.key")),
        (value_append, "mode", json!("append")),
        (value_append, "state_capacity", json!(8)),
        (value, "semantics", json!("sliding_window")),
        (value, "axis", json!(1)),
        (probabilities, "axis", json!(2)),
        (context, "group_size", json!(1)),
    ] {
        let mut different = graph.clone();
        different.operations[op].attributes[attribute] = substitute;
        assert!(
            matches!(check(&different), Err(Error::Binding)),
            "attribute {attribute}"
        );
    }
    for op in [mask, value_append, value, probabilities, context] {
        let mut different = graph.clone();
        different.operations[op].output_shape[3] -= 1;
        assert!(matches!(check(&different), Err(Error::Binding)));
    }
    for kind in [StateKind::Key, StateKind::Value] {
        let mut different = graph.clone();
        different
            .state_outputs
            .iter_mut()
            .find(|state| state.kind == kind)
            .unwrap()
            .maximum_sequence -= 1;
        assert!(matches!(check(&different), Err(Error::Binding)));
    }
}
