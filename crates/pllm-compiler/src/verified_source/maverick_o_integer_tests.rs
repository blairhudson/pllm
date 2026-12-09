use super::super::super::super::super::super::super::join_layer;
use super::super::super::super::super::super::super::tests::oracle_q8;
use super::super::super::super::super::tests::{
    accepted_norm, identity_codes, q8_word, seal_distinct_norm_fixture, used,
};
use super::*;

#[test]
fn accepted_o_matches_ordered_integer_fixture_and_checks_release() {
    let (host, ordinals) = seal_distinct_norm_fixture(true);
    let norm = accepted_norm(&host);
    let catalog = join_layer(norm.reader(), [2; 32], 0, &ordinals[..7]).unwrap();
    let [q, k, v, o] = [0, 1, 2, 3].map(|i| catalog.fp8_projection(ordinals[i]).unwrap());
    let sources = [&q, &k, &v];
    let permutation = std::array::from_fn(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&permutation, &ones);
    let pins = codes.pins().unwrap();
    let context = || {
        ContextRequest::admit(
            sources,
            sources.map(|source| source.tile_pin(0, 0)),
            pins,
            codes,
            &norm,
            RotarySpec::generated_prefill(),
        )
        .unwrap()
    };
    let baseline = used(&host.0);
    assert!(matches!(
        IntegerOutputRequest::admit(context(), &q),
        Err(PairError::Source(Error::Binding))
    ));
    assert_eq!(used(&host.0), baseline);

    let cancelled = AtomicBool::new(false);
    let output = IntegerOutputRequest::admit(context(), &o)
        .unwrap()
        .run(&cancelled)
        .unwrap();
    let mut hash = Sha256::new();
    for word in output.words.iter().flatten() {
        hash.update(word.to_le_bytes());
    }
    assert_eq!(
        format!("{:x}", hash.finalize()),
        "b6fa73a645f3eb457eaa9378bc1bce15bb8508161b118387b95a1e8844e0ff22"
    );
    assert_eq!(
        used(&host.0),
        baseline + size_of::<Inputs<SIDE>>() + size_of::<OwnedExternalCharge>()
    );
    drop(output);
    assert_eq!(used(&host.0), baseline);

    for fault in [
        LateFault::Reply(ReplyFault::Original),
        LateFault::Reply(ReplyFault::Auxiliary),
        LateFault::Cancel,
    ] {
        let cancellation = matches!(fault, LateFault::Cancel);
        let mut request = IntegerOutputRequest::admit(context(), &o).unwrap();
        request.late_fault = Some(fault);
        let result = request.run(&cancelled);
        if cancellation {
            assert!(matches!(result, Err(PairError::Cancelled)));
            assert!(cancelled.load(Ordering::Acquire));
        } else {
            assert!(matches!(
                result,
                Err(PairError::Capsule(CapsuleError::Rejected))
            ));
        }
        assert_eq!(used(&host.0), baseline);
    }
}

#[test]
fn accepted_o_rejects_substitution_order_and_incomplete_coverage() {
    let (host, ordinals) = seal_distinct_norm_fixture(true);
    let norm = accepted_norm(&host);
    let catalog = join_layer(norm.reader(), [2; 32], 0, &ordinals[..7]).unwrap();
    let [q, k, v, o] = [0, 1, 2, 3].map(|i| catalog.fp8_projection(ordinals[i]).unwrap());
    let sources = [&q, &k, &v];
    let permutation = std::array::from_fn(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&permutation, &ones);
    let codes = PinnedCodes::new(codes, codes.pins().unwrap()).unwrap();
    let admit = || {
        let context = ContextRequest::admit(
            sources,
            sources.map(|source| source.tile_pin(0, 0)),
            codes.pins,
            codes.descriptions,
            &norm,
            RotarySpec::generated_prefill(),
        )
        .unwrap();
        IntegerOutputRequest::admit(context, &o).unwrap()
    };
    let baseline = used(&host.0);
    let IntegerOutputRequest {
        context,
        source,
        grid,
        plan,
        charge,
        ..
    } = admit();
    let other = admit();
    let cancelled = AtomicBool::new(false);
    let context = context.run().unwrap();
    let cert = Certificate::build(source, grid, codes.pins, &context, &cancelled).unwrap();
    let other_context = other.context.run().unwrap();
    let other_cert =
        Certificate::build(source, grid, codes.pins, &other_context, &cancelled).unwrap();
    assert_eq!(*cert.inputs, *other_cert.inputs);
    // Independent clear projection for a partial row: confirms append sees
    // verified, centered Q16 words rather than a mock or prematurely rounded word.
    let expected: i64 = (0..DIMENSION)
        .map(|column| oracle_q8(0, column) * q8_word(context.words[0][0][column]))
        .sum();
    let rejected = |result| matches!(result, Err(PairError::Capsule(CapsuleError::Binding)));

    let mut scope = cert.tile_scope(0);
    let mut foreign_scope = other_cert.tile_scope(0);
    let mut foreign = foreign_scope.publish(plan, codes).unwrap();
    let foreign_pair = foreign.verify(0, &other.charge).unwrap();
    let mut barrier = Barrier::new(&cert).unwrap();
    assert!(rejected(barrier.append(foreign.scope, 0, foreign_pair)));
    assert!(barrier.finish().is_err());
    drop(foreign);

    let mut published = scope.publish(plan, codes).unwrap();
    let first = published.verify(0, &charge).unwrap();
    let field = first.pair.accepted().outputs()[0].values()[0];
    assert_eq!(lift(field, cert.tiles[0].bounds[0][0]).unwrap(), expected);
    let mut incomplete = Barrier::new(&cert).unwrap();
    incomplete.append(published.scope, 0, first).unwrap();
    assert!(incomplete.finish().is_err());

    let second = published.verify(1, &charge).unwrap();
    let mut unordered = Barrier::new(&cert).unwrap();
    assert!(rejected(unordered.append(published.scope, 1, second)));
    assert!(unordered.finish().is_err());

    let mut third = published.verify(2, &charge).unwrap();
    third.key.positions.swap(0, 1);
    let mut substituted = Barrier::new(&cert).unwrap();
    assert!(rejected(substituted.append(published.scope, 2, third)));
    assert!(substituted.finish().is_err());
    drop(published);
    drop((cert, other_cert, context, other_context));
    drop((charge, other.charge));
    assert_eq!(used(&host.0), baseline);
}
