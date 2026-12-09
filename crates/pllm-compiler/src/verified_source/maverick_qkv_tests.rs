use super::super::super::super::tests::{oracle_bf16, oracle_q8};
use super::super::super::super::{join_layer, MAX_PROGRAM_BYTES};
use super::super::tests::{
    accepted_norm, fixture_gamma, fixture_norm_words, identity_codes, oracle_norm, q8_word,
    seal_distinct_norm_fixture, used, ACCEPTED_TOKENS,
};
use super::*;

#[test]
fn sealed_qkv_prefix_matches_independent_words_and_rejects_final_pair_faults() {
    let (host, ordinals) = seal_distinct_norm_fixture(true);
    let norm = accepted_norm(&host);
    let reader = norm.reader();
    let catalog = join_layer(reader, [2; 32], 0, &ordinals[..7]).unwrap();
    let sources = [0, 1, 2].map(|i| catalog.fp8_projection(ordinals[i]).unwrap());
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
    drop(output);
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
}
