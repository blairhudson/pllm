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

    let mut barrier = Barrier::new(&cert).unwrap();
    drop(barrier.publish_next(plan, codes).unwrap());
    let mut foreign = PublishedO::publish(&other_cert, 0, plan, codes).unwrap();
    let foreign_pair = foreign.verify(0, &other.charge).unwrap();
    assert!(rejected(barrier.append(0, foreign_pair)));
    assert!(barrier.finish().is_err());
    drop(foreign);

    let mut incomplete = Barrier::new(&cert).unwrap();
    let mut published = incomplete.publish_next(plan, codes).unwrap();
    let first = published.verify(0, &charge).unwrap();
    let field = first.pair.accepted().outputs()[0].values()[0];
    assert_eq!(lift(field, cert.tiles[0].bounds[0][0]).unwrap(), expected);
    incomplete.append(0, first).unwrap();
    assert!(incomplete.finish().is_err());
    drop(published);

    let mut unordered = Barrier::new(&cert).unwrap();
    let mut published = unordered.publish_next(plan, codes).unwrap();
    drop(published.verify(0, &charge).unwrap());
    let second = published.verify(1, &charge).unwrap();
    assert!(rejected(unordered.append(1, second)));
    assert!(unordered.finish().is_err());
    drop(published);

    // The barrier itself will not rearm the first tile, even if its issued
    // protocol owner has already been dropped.
    let mut duplicate = Barrier::new(&cert).unwrap();
    drop(duplicate.publish_next(plan, codes).unwrap());
    assert!(matches!(
        duplicate.publish_next(plan, codes),
        Err(PairError::Capsule(CapsuleError::Binding))
    ));
    assert!(duplicate.reducer.is_none());
    assert!(duplicate.finish().is_err());

    // Same certificate, tile, codes, algebra, attempt, mode, and slots.
    // Only the split session differs, and ordinal 1 is the next valid append.
    let mut barrier = Barrier::new(&cert).unwrap();
    let mut published = barrier.publish_next(plan, codes).unwrap();
    let first = published.verify(0, &charge).unwrap();
    let intended_session = first.pair.accepted().outputs()[0].header().session;
    barrier.append(0, first).unwrap();
    drop(published);
    let mut replacement = PublishedO::publish(&cert, 0, plan, codes).unwrap();
    drop(replacement.verify(0, &charge).unwrap());
    let second = replacement.verify(1, &charge).unwrap();
    assert_eq!(barrier.next_ordinal, 1);
    assert!(std::ptr::eq(second.certificate, &cert));
    assert!(second.key == cert.key(1).unwrap());
    let publication = barrier.publication.as_ref().unwrap();
    assert_eq!(publication.session, intended_session);
    assert_eq!(replacement.protocol.binding.tile, second.key.tile);
    assert_eq!(replacement.protocol.binding.codes, cert.codes);
    let replacement_session = replacement.protocol.client.session_id();
    assert_ne!(replacement_session, intended_session);
    for (slot, output) in second.pair.accepted().outputs().iter().enumerate() {
        assert_eq!(
            output.header(),
            Header {
                publication: publication.algebra,
                session: replacement_session,
                attempt: 1,
                mode: Mode::Batch,
                slot: slot as u8,
            }
        );
    }
    assert!(rejected(barrier.append(1, second)));
    assert!(barrier.reducer.is_none());
    assert!(barrier.finish().is_err());
    drop(replacement);

    // Reach the actual next ordinal with the intended publication and session
    // before substituting just the slot-to-position assignment.
    let mut barrier = Barrier::new(&cert).unwrap();
    let mut published = barrier.publish_next(plan, codes).unwrap();
    for ordinal in 0..2 {
        barrier
            .append(ordinal, published.verify(ordinal, &charge).unwrap())
            .unwrap();
    }
    let mut third = published.verify(2, &charge).unwrap();
    assert_eq!(barrier.next_ordinal, 2);
    let expected = cert.key(2).unwrap();
    assert!(third.key == expected);
    let publication = barrier.publication.as_ref().unwrap();
    for (slot, output) in third.pair.accepted().outputs().iter().enumerate() {
        assert_eq!(
            output.header(),
            Header {
                publication: publication.algebra,
                session: publication.session,
                attempt: expected.attempt,
                mode: Mode::Batch,
                slot: slot as u8,
            }
        );
    }
    third.key.positions.swap(0, 1);
    assert_ne!(third.key.positions, expected.positions);
    assert!(rejected(barrier.append(2, third)));
    assert!(barrier.reducer.is_none());
    assert!(barrier.finish().is_err());
    drop(published);

    drop((cert, other_cert, context, other_context));
    drop((charge, other.charge));
    assert_eq!(used(&host.0), baseline);
}
