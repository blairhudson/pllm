use super::*;

fn context() -> Context {
    Context {
        plan: [1; 32],
        session: [2; 32],
        operation: [3; 32],
        first_tensor_index: 4,
    }
}

#[test]
fn exact_products_and_encoded_material_have_matched_geometry() {
    for bits in [1, 17, 32, 50, 64] {
        let ring = mask(bits).unwrap();
        for lanes in [1, 7, 256, MAX_LANES] {
            for mode in [Mode::Unseeded, Mode::Seeded] {
                let packets = issue_batch(context(), bits, lanes, mode).unwrap();
                let expected = match mode {
                    Mode::Unseeded => [HEADER_BYTES + TRIPLE_BYTES * lanes; 2],
                    Mode::Seeded => [
                        HEADER_BYTES + SEED_BYTES,
                        HEADER_BYTES + SEED_BYTES + WORD_BYTES * lanes,
                    ],
                };
                assert_eq!(packets.each_ref().map(Packet::encoded_bytes), expected);
                let [a, b] = packets;
                let a = a.expand().unwrap();
                let b = b.expand().unwrap();
                let left = vec![[1, ring]; lanes];
                let right: Vec<_> = (0..lanes)
                    .map(|i| [(ring - 1).wrapping_sub(i as u64) & ring, 0])
                    .collect();
                let (a, a_message) = a.open(&left).unwrap();
                let (b, b_message) = b.open(&right).unwrap();
                let a = a.finish(&b_message).unwrap();
                let b = b.finish(&a_message).unwrap();
                for (i, (a, b)) in a.iter().zip(b.iter()).enumerate() {
                    let x = ring.wrapping_sub(i as u64) & ring;
                    let expected = (u128::from(x) * u128::from(ring)) & u128::from(ring);
                    assert_eq!(u128::from(a.wrapping_add(*b) & ring), expected);
                }
            }
        }
    }
}

#[test]
fn same_holder_and_replayed_foreign_openings_are_rejected() {
    let issue = || issue_batch(context(), 50, 1, Mode::Seeded).unwrap();
    let open = |packet: Packet| packet.expand().unwrap().open(&[[0, 0]]).unwrap();
    let [a, b] = issue();
    let [a_next, b_next] = issue();
    assert_ne!(
        &a.0[HEADER_BYTES..HEADER_BYTES + SEED_BYTES],
        &b.0[HEADER_BYTES..HEADER_BYTES + SEED_BYTES]
    );
    assert_ne!(&a.0[..32], &b_next.0[..32]);
    let (a, a_message) = open(a);
    let (b, b_message) = open(b);
    let (a_next, _) = open(a_next);
    assert!(matches!(a_next.finish(&b_message), Err(Error::Context)));
    assert!(matches!(a.finish(&a_message), Err(Error::Context)));
    assert!(b.finish(&a_message).is_ok());
}

#[test]
fn stream_domain_distinguishes_batch_holder_and_lane() {
    let seed = [1; SEED_BYTES];
    let binding = [2; 32];
    let base = stream(&seed, &binding, 0);
    let expected = words(&base, u64::MAX, 0);
    assert_ne!(*expected, *words(&stream(&seed, &[3; 32], 0), u64::MAX, 0));
    assert_ne!(*expected, *words(&stream(&seed, &binding, 1), u64::MAX, 0));
    assert_ne!(*expected, *words(&base, u64::MAX, 1));
}

#[test]
fn validates_batch_and_canonical_operands() {
    for bits in [0, 65] {
        assert!(matches!(
            issue_batch(context(), bits, 1, Mode::Seeded),
            Err(Error::Domain)
        ));
    }
    for count in [0, MAX_LANES + 1] {
        assert!(matches!(
            issue_batch(context(), 50, count, Mode::Seeded),
            Err(Error::Resource)
        ));
    }
    let [a, b] = issue_batch(context(), 50, 1, Mode::Seeded).unwrap();
    assert!(matches!(a.expand().unwrap().open(&[]), Err(Error::Domain)));
    assert!(matches!(
        b.expand().unwrap().open(&[[1 << 50, 0]]),
        Err(Error::Domain)
    ));
}
