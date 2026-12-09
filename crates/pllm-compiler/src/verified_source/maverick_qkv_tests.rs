use super::super::super::super::tests::{oracle_bf16, oracle_q8};
use super::super::super::super::{join_layer, MAX_PROGRAM_BYTES};
use super::super::tests::{
    accepted_norm, fixture_gamma, fixture_norm_words, identity_codes, oracle_norm, q8_word,
    seal_distinct_norm_fixture, used, ACCEPTED_TOKENS,
};
use super::*;
use pllm_core::field_float::{context_row_bf16_into, context_row_bf16_work};

#[test]
fn sealed_qkv_prefix_matches_independent_words_and_rejects_final_pair_faults() {
    let (host, ordinals) = seal_distinct_norm_fixture(true);
    let norm = accepted_norm(&host);
    let reader = norm.reader();
    let catalog = join_layer(reader, [2; 32], 0, &ordinals[..7]).unwrap();
    let sources = [0, 1, 2].map(|i| catalog.fp8_projection(ordinals[i]).unwrap());
    let o = catalog.fp8_projection(ordinals[3]).unwrap();
    let [q, k, v] = sources.each_ref();
    let origins = sources.each_ref().map(|source| source.tile_pin(0, 0));
    let indices = std::array::from_fn(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&indices, &ones);
    let pins = codes.pins().unwrap();
    let admit = || QkvRequest::admit([q, k, v], origins, pins, codes, &norm);
    let baseline = used(&host.0);

    assert!(matches!(
        QkvRequest::admit([q, v, k], origins, pins, codes, &norm),
        Err(PairError::Capsule(CapsuleError::Binding))
    ));
    assert!(matches!(
        QkvRequest::admit(
            [q, v, k],
            [origins[0], origins[2], origins[1]],
            pins,
            codes,
            &norm
        ),
        Err(PairError::Source(Error::Binding))
    ));
    let (foreign, foreign_ordinals) = seal_distinct_norm_fixture(true);
    let foreign_norm = accepted_norm(&foreign);
    let foreign_catalog =
        join_layer(foreign_norm.reader(), [2; 32], 0, &foreign_ordinals[..7]).unwrap();
    let foreign_v = foreign_catalog.fp8_projection(foreign_ordinals[2]).unwrap();
    assert!(matches!(
        QkvRequest::admit(
            [q, k, &foreign_v],
            [origins[0], origins[1], foreign_v.tile_pin(0, 0)],
            pins,
            codes,
            &norm
        ),
        Err(PairError::Source(Error::Binding))
    ));

    let grids = [
        bound_grid::<SIDE, SIDE>(q.0.shape(), &q.1).unwrap(),
        bound_grid::<WIDTH, SIDE>(k.0.shape(), &k.1).unwrap(),
        bound_grid::<WIDTH, SIDE>(v.0.shape(), &v.1).unwrap(),
    ];
    assert_eq!(grids.map(|grid| grid.tile_count()), [16, 8, 8]);
    assert_eq!(grids.map(|grid| grid.batch_count()), [64, 32, 32]);
    assert_eq!(
        grids.map(|grid| grid.claim_count()),
        [Ok(128), Ok(64), Ok(64)]
    );
    assert_eq!(HEAD_NORMS, 24);
    let (bytes, _) = prefix_quote(AllocationPlan::bounded().unwrap(), grids).unwrap();
    let blocker = {
        let inspection = reader.inspect_idle().unwrap();
        let parts = inspection.parts();
        let pad = MAX_PROGRAM_BYTES + 1 - baseline - bytes - 2 * size_of::<OwnedExternalCharge>();
        parts.final_custody.root.charge_external(pad).unwrap()
    };
    assert!(matches!(admit(), Err(PairError::Source(Error::Bounds))));
    drop(blocker);
    assert_eq!(used(&host.0), baseline);

    for fault in [ReplyFault::Original, ReplyFault::Auxiliary] {
        let mut request = admit().unwrap();
        assert_eq!(request.horizon.limit, 128);
        assert_eq!(
            used(&host.0),
            baseline + bytes + size_of::<OwnedExternalCharge>()
        );
        request.final_fault = Some(fault);
        assert!(matches!(
            request.run(),
            Err(PairError::Capsule(CapsuleError::Rejected))
        ));
        assert_eq!(used(&host.0), baseline);
    }
    let output = admit().unwrap().run().unwrap();
    let q_gamma = fixture_gamma::<WIDTH>();
    let k_gamma = q_gamma.map(|word| word ^ 0x8000);
    for (position, token) in ACCEPTED_TOKENS.into_iter().enumerate() {
        let input = fixture_norm_words(token as usize).map(q8_word);
        let dot = |row| {
            (0..SIDE)
                .map(|col| oracle_q8(row, col) * input[col])
                .sum::<i64>()
        };
        for head in 0..Q_HEADS {
            let projected = std::array::from_fn(|col| oracle_bf16(dot(head * WIDTH + col)));
            assert_eq!(
                output.query()[head][position],
                oracle_norm(&projected, &q_gamma),
                "query token {token}, head {head}"
            );
        }
        let projected = std::array::from_fn(|col| oracle_bf16(dot(col)));
        let value = std::array::from_fn(|col| oracle_bf16(-dot(col)));
        assert_eq!(
            output.key()[0][position],
            oracle_norm(&projected, &k_gamma),
            "key token {token}"
        );
        assert_eq!(output.value()[0][position], value, "value token {token}");
    }
    assert!(matches!(
        check_singleton_o(output, &o),
        Err(PairError::NoWrap)
    ));
    assert_eq!(used(&host.0), baseline);

    // Scalar binding regressions against copies of the actual sealed graph.
    // These copies cannot mint an operand or enter the consuming request.
    let inspection = reader.inspect_idle().unwrap();
    let parts = inspection.parts();
    let ops = &parts.final_custody.original.plan().prefill.operations;
    let bound = bind_heads(ops, [&q.0, &k.0, &v.0]).unwrap();
    let index = ops
        .iter()
        .position(|op| std::ptr::eq(op, bound[1]))
        .unwrap();
    let mut substituted = ops.clone();
    substituted[index].attributes["epsilon"] = serde_json::json!("0.000002");
    assert!(matches!(
        bind_heads(&substituted, [&q.0, &k.0, &v.0]),
        Err(Error::Binding)
    ));
    substituted[index].attributes["epsilon"] = bound[1].attributes["epsilon"].clone();
    substituted[index].attributes["weight"] = bound[0].attributes["weight"].clone();
    assert!(matches!(
        bind_heads(&substituted, [&q.0, &k.0, &v.0]),
        Err(Error::Binding)
    ));
    substituted[index].attributes["weight"] = bound[1].attributes["weight"].clone();
    let q_heads = substituted
        .iter_mut()
        .find(|op| op.id == bound[0].inputs[0])
        .unwrap();
    q_heads.output_shape.swap(1, 2);
    assert!(matches!(
        bind_heads(&substituted, [&q.0, &k.0, &v.0]),
        Err(Error::Binding)
    ));

    let rope_index = ops
        .iter()
        .position(|op| {
            op.operator == ModelOperator::RotaryEmbedding && op.inputs.first() == Some(&bound[1].id)
        })
        .unwrap();
    for (key, wrong) in [
        ("pairing", serde_json::json!("interleaved")),
        ("theta", serde_json::json!(1_000_000)),
    ] {
        let mut substituted = ops.clone();
        substituted[rope_index].attributes[key] = wrong;
        assert!(matches!(
            bind_heads(&substituted, [&q.0, &k.0, &v.0]),
            Err(Error::Binding)
        ));
    }
    let mut substituted = ops.clone();
    substituted[rope_index].inputs[1] = "input.tokens".to_owned();
    assert!(matches!(
        bind_heads(&substituted, [&q.0, &k.0, &v.0]),
        Err(Error::Binding)
    ));
}

/// Origin-only diagnostic. A singleton causal row has BF16 probability one
/// for any finite score. This does not execute rotary, scores or softmax.
fn check_singleton_o(output: QkvOutput<'_, '_>, o: &Fp8Projection<'_>) -> Result<(), PairError> {
    let [q, k, v] = output._source;
    assert!(std::ptr::eq(o.0.reader, v.0.reader));
    let reader = o.0.reader;
    let charge = {
        let inspection = reader.inspect_idle()?;
        let parts = inspection.parts();
        let graph = &parts.final_custody.original.plan().prefill;
        let work = context_row_bf16_work(1, WIDTH).unwrap();
        let bytes = 4 * (size_of::<Matrix>() + SIDE * (2 + 8 + 8));
        let charge = admit_reader(&parts, bytes, (work * Q_HEADS + 2 * bytes) as u64)?;
        let ops = &graph.operations;
        let follow = |op: &ModelOperation, operator| {
            unique(ops, |next| {
                next.layer == op.layer
                    && next.operator == operator
                    && next.inputs.first() == Some(&op.id)
            })
            .unwrap()
        };
        let [q_norm, k_norm] = bind_heads(ops, [&q.0, &k.0, &v.0])?;
        let q_rope = follow(q_norm, ModelOperator::RotaryEmbedding);
        let k_rope = follow(k_norm, ModelOperator::RotaryEmbedding);
        let v_heads = follow(&ops[v.0.operation], ModelOperator::Reshape);
        let visible = |op| {
            let append = follow(op, ModelOperator::KvCacheAppend);
            assert_eq!(append.attributes["mode"], "initialize");
            assert_eq!(
                append.inputs[1..],
                [
                    "input.positions",
                    "input.attention_mask",
                    "input.sequence_lengths"
                ]
            );
            let view = follow(append, ModelOperator::CacheSuffix);
            assert_eq!(view.attributes["semantics"], "visible_valid_prefix");
            view
        };
        let scores = follow(q_rope, ModelOperator::AttentionScores);
        assert_eq!(scores.inputs[1], visible(k_rope).id);
        assert_eq!(scores.attributes["group_size"], Q_HEADS);
        let scale = follow(scores, ModelOperator::AttentionScale);
        assert_eq!(scale.attributes["head_dim"], WIDTH);
        let mask = follow(scale, ModelOperator::CausalMask);
        assert_eq!(mask.inputs[1], "input.positions");
        let probabilities = follow(mask, ModelOperator::Softmax);
        assert_eq!(probabilities.attributes["axis"], -1);
        let context = follow(probabilities, ModelOperator::AttentionValues);
        assert_eq!(context.inputs[1], visible(v_heads).id);
        assert_eq!(context.attributes["group_size"], Q_HEADS);
        let hidden = follow(context, ModelOperator::Reshape);
        assert_eq!(hidden.attributes["layout"], "batch_sequence_hidden");
        assert_eq!(ops[o.0.operation].inputs.as_slice(), [hidden.id.as_str()]);
        charge
    };
    let mut context = Zeroizing::new([0; SIDE]);
    let value = &output.value()[0][0];
    for head in context.chunks_exact_mut(WIDTH) {
        context_row_bf16_into(
            &[0x3f80],
            value,
            head,
            context_row_bf16_work(1, WIDTH).unwrap(),
        )
        .unwrap();
        assert_eq!(head, value);
    }
    let mut input = Zeroizing::new([0; SIDE]);
    import_bf16_q8_into(context.as_slice(), &mut *input, 2 * SIDE).unwrap();

    // Independent absolute-term oracle from the fixture coefficients and
    // dense V projection, with no reuse of the imported O matrix or Q8 words.
    let first = fixture_norm_words(ACCEPTED_TOKENS[0] as usize).map(q8_word);
    let expected = std::array::from_fn::<_, WIDTH, _>(|row| {
        q8_word(oracle_bf16(
            -(0..SIDE)
                .map(|col| oracle_q8(row, col) * first[col])
                .sum::<i64>(),
        ))
    });
    let exact_abs = (0..SIDE)
        .map(|row| {
            (0..SIDE)
                .map(|col| (oracle_q8(row, col) * expected[col % WIDTH]).unsigned_abs())
                .sum::<u64>()
        })
        .max()
        .unwrap();
    assert_eq!(CENTERED_LIMIT, 1_006_632_960);
    assert_eq!(exact_abs, 2_617_797_760);
    assert!(exact_abs > CENTERED_LIMIT);

    let mut row_l1 = Zeroizing::new([0; SIDE]);
    for row in (0..SIDE).step_by(DIMENSION) {
        for col in (0..SIDE).step_by(DIMENSION) {
            let tile = o.tile(row, col)?;
            let mut matrix = Zeroizing::new([0; WORDS]);
            tile.import_field(&mut matrix, &mut row_l1[row..][..DIMENSION])?;
        }
    }
    let result = check_input_no_wrap(input.as_slice(), *row_l1.iter().max().unwrap());
    drop((row_l1, input, context, output, charge));
    result
}
