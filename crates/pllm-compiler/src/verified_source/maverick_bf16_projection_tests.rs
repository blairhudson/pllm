use super::super::super::super::super::{raw_fixture::Fixture, RawGraph};
use super::super::super::super::tests::{oracle_bf16, seal_fixture, Host, LAYER_CONFIG};
use super::super::tests::{accepted_norm, identity_codes, used, ACCEPTED_TOKENS};
use super::*;
use pllm_models::ModelOperator;

fn weight(row: usize, column: usize) -> u16 {
    match (row, column) {
        (0, _) => 0x4100,
        (1, _) => 0xc100,
        (2..=7, 0..=3) => 0x4100,
        (2..=4, 4) => 0x3e00,
        (5..=7, 4) => 0x3ec0,
        (2 | 5, 255) => 0xbb80,
        (4 | 7, 255) => 0x3b80,
        (2..=7, _) => 0,
        _ => {
            let pattern = [0x4100, 0xc0e0, 0x3f80, 0xbf40, 0x3e80, 0, 0x3b00, 0x3bc0];
            pattern[(row * 11 + column * 5 + column / DIMENSION) % pattern.len()]
        }
    }
}

fn is_negative(position: usize, column: usize) -> bool {
    if position == 0 || position == POSITIONS - 1 || column < 5 || column == SIDE - 1 {
        return position != 0 && (position == POSITIONS - 1 || position % 2 == 0);
    }
    matches!((column + position * 3) % 7, 1 | 3 | 5)
}

fn signed(position: usize, column: usize, full: u16, nudge: u16) -> u16 {
    let small = position != 0 && position != POSITIONS - 1 && column == SIDE - 1;
    (if small { nudge } else { full }) | (u16::from(is_negative(position, column)) << 15)
}

fn kv_weight(value: bool, row: usize, column: usize) -> u16 {
    // One nonzero term per column tile, with distinct signed K and V matrices.
    if column % DIMENSION != row % DIMENSION {
        return 0;
    }
    let words = if value {
        [0xc000, 0x3ea0, 0x4000, 0xbf80]
    } else {
        [0x3f80, 0xc000, 0x3f00, 0x4040]
    };
    words[(row / DIMENSION + column / DIMENSION) % words.len()]
}

fn seal() -> (Host, Vec<usize>) {
    seal_with_q(weight)
}

fn seal_with_q(q_word: impl Fn(usize, usize) -> u16) -> (Host, Vec<usize>) {
    let mut fixture = Fixture::from_config(LAYER_CONFIG);
    // Tied readout uses the original embedding descriptor, no synthetic alias.
    assert!(!fixture
        .tensors
        .iter()
        .any(|tensor| tensor.name == "lm_head.weight"));
    let shard_len = fixture.files[2].1.len();
    let seed = fixture.seed.as_mut().unwrap();
    seed.admit_collection(
        0,
        seed.collection_charge.payload_bytes(),
        (shard_len + 4 * (SIDE * SIDE + 2 * WIDTH * SIDE + POSITIONS * SIDE + SIDE)) as u64,
    )
    .unwrap();
    let extent = |name| {
        fixture
            .tensors
            .iter()
            .find(|tensor| tensor.name == name)
            .unwrap()
            .begin as usize
    };
    let q = extent("model.layers.0.self_attn.q_proj.weight");
    let k = extent("model.layers.0.self_attn.k_proj.weight");
    let v = extent("model.layers.0.self_attn.v_proj.weight");
    let embedding = extent("model.embed_tokens.weight");
    let gamma = extent("model.layers.0.input_layernorm.weight");
    let shard = &mut fixture.files[2].1;
    let start = 8 + u64::from_le_bytes(shard[..8].try_into().unwrap()) as usize;
    let mut put = |offset, word: u16| {
        shard[start + offset..start + offset + 2].copy_from_slice(&word.to_le_bytes());
    };
    for row in 0..SIDE {
        put(gamma + row * 2, 0x4100); // gamma = 8
        for column in 0..SIDE {
            put(q + 2 * (row * SIDE + column), q_word(row, column));
            if row < WIDTH {
                put(k + 2 * (row * SIDE + column), kv_weight(false, row, column));
                put(v + 2 * (row * SIDE + column), kv_weight(true, row, column));
            }
        }
    }
    for (position, token) in ACCEPTED_TOKENS.into_iter().enumerate() {
        for column in 0..SIDE {
            // ±1 with one optional ±2^-11 lane. The cast-before-gamma norm
            // rounds the inverse RMS to 1 at these BF16 lanes.
            put(
                embedding + 2 * (token as usize * SIDE + column),
                signed(position, column, 0x3f80, 0x3a00),
            );
        }
    }
    fixture.hashes[2] = Sha256::digest(shard).into();
    seal_fixture(fixture, LAYER_CONFIG)
}

#[test]
fn sealed_first_norm_q_matches_independent_once_rounded_bf16_oracle() {
    let (host, ordinals) = seal();
    let norm = accepted_norm(&host);
    for (position, row) in norm.words().chunks_exact(SIDE).enumerate() {
        assert_eq!(
            row,
            &std::array::from_fn::<_, SIDE, _>(|column| {
                signed(position, column, 0x4100, 0x3b80)
            })
        );
    }
    let q = Bf16Projection::bind(norm.reader(), [2; 32], RawGraph::Prefill, ordinals[0]).unwrap();
    let origin = q.tile_pin(0).unwrap();
    let permutation = std::array::from_fn(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&permutation, &ones);
    let request = Bf16ProjectionRequest::<SIDE>::admit(
        &q,
        origin,
        &norm,
        [2; 32],
        codes.pins().unwrap(),
        codes,
    )
    .unwrap();
    assert_eq!(request.grid.batch_count(), 64);
    let output = request.run(&AtomicBool::new(false)).unwrap();
    let words = output.words();
    assert_eq!(words[0][..2], [0x4680, 0xc680]);
    assert_eq!(words[7][..2], [0xc680, 0x4680]);
    assert_eq!(
        words[1][2..8],
        [0x4380, 0x4380, 0x4381, 0x4381, 0x4382, 0x4382]
    );
    assert_eq!(
        words[2][2..8],
        [0xc380, 0xc380, 0xc381, 0xc381, 0xc382, 0xc382]
    );
    let mut hash = Sha256::new();
    for &word in words.iter().flatten() {
        hash.update(word.to_le_bytes());
    }
    // e9a61415 Python oracle, preserving all weights, endpoint positions
    // and nudge lanes; replace the other activation magnitudes with 8, keeping
    // each sign so the fixture can be generated by the sealed first norm.
    assert_eq!(
        format!("{:x}", hash.finalize()),
        "f7955ab2ea340b43374ea2d8fcb397a04eb569005b356616934831efb4c66331"
    );
}

fn oracle_q8(word: u16) -> i128 {
    let value = f64::from(f32::from_bits(u32::from(word) << 16));
    (value * 256.0).round_ties_even() as i128
}

fn assert_projection<const ROWS: usize>(
    actual: &Inputs<ROWS>,
    weight: impl Fn(usize, usize) -> u16,
) {
    for (position, row) in actual.iter().enumerate() {
        for (index, &word) in row.iter().enumerate() {
            let dot = (0..SIDE)
                .map(|column| {
                    oracle_q8(weight(index, column))
                        * oracle_q8(signed(position, column, 0x4100, 0x3b80))
                })
                .sum::<i128>();
            let expected = oracle_bf16(i64::try_from(dot).unwrap());
            assert_eq!(word, expected, "position {position}, row {index}");
        }
    }
}

#[test]
fn sealed_bf16_qkv_binds_roles_and_matches_independent_oracle() {
    let (host, ordinals) = seal();
    let (foreign_host, foreign_ordinals) = seal();
    let norm = accepted_norm(&host);
    let foreign_norm = accepted_norm(&foreign_host);
    let sources = [ordinals[0], ordinals[1], ordinals[2]]
        .map(|op| Bf16Projection::bind(norm.reader(), [2; 32], RawGraph::Prefill, op).unwrap());
    let sources = sources.each_ref();
    let [q, k, v] = sources;
    let foreign_v = Bf16Projection::bind(
        foreign_norm.reader(),
        [2; 32],
        RawGraph::Prefill,
        foreign_ordinals[2],
    )
    .unwrap();
    let origins = sources.map(|source| source.tile_pin(0).unwrap());
    let permutation = std::array::from_fn(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&permutation, &ones);
    let pins = codes.pins().unwrap();
    let baseline = used(&host.0);
    let run = |sources, origins, lock| {
        run_bf16_qkv(
            sources,
            origins,
            &norm,
            lock,
            pins,
            codes,
            &AtomicBool::new(false),
            None,
        )
    };
    assert_eq!(foreign_v.tile_pin(0).unwrap(), origins[2]);
    for (candidate, origin, lock) in [
        ([q, v, k], [origins[0], origins[2], origins[1]], [2; 32]),
        ([q, k, &foreign_v], origins, [2; 32]),
        (sources, [origins[0], origins[2], origins[1]], [2; 32]),
        (sources, origins, [3; 32]),
    ] {
        assert!(matches!(
            run(candidate, origin, lock),
            Err(PairError::Source(Error::Binding))
        ));
        assert_eq!(used(&host.0), baseline);
    }
    let output = run(sources, origins, [2; 32]).unwrap();
    let (q, k, v) = output.words();
    assert_projection(q, weight);
    assert_projection(k, |row, column| kv_weight(false, row, column));
    assert_projection(v, |row, column| kv_weight(true, row, column));
    assert_ne!(k, v);
    drop(output);
    assert_eq!(used(&host.0), baseline);
}

#[test]
fn sealed_bf16_qkv_final_value_fault_retires_all_unpublished_outputs() {
    for fault in [
        LateFault::Reply(ReplyFault::Auxiliary),
        LateFault::LostReceipt,
        LateFault::Cancel,
    ] {
        let (host, ordinals) = seal();
        let norm = accepted_norm(&host);
        let sources = [ordinals[0], ordinals[1], ordinals[2]]
            .map(|op| Bf16Projection::bind(norm.reader(), [2; 32], RawGraph::Prefill, op).unwrap());
        let sources = sources.each_ref();
        let origins = sources.map(|source| source.tile_pin(0).unwrap());
        let baseline = used(&host.0);
        let permutation = std::array::from_fn(|i| i as u32);
        let ones = [1; SECONDARY_LENGTH];
        let codes = identity_codes(&permutation, &ones);
        let cancelled = AtomicBool::new(false);
        let result = run_bf16_qkv(
            sources,
            origins,
            &norm,
            [2; 32],
            codes.pins().unwrap(),
            codes,
            &cancelled,
            Some(fault),
        );
        match fault {
            LateFault::Reply(_) => {
                assert!(matches!(
                    result,
                    Err(PairError::Capsule(CapsuleError::Rejected))
                ));
            }
            LateFault::LostReceipt => assert!(matches!(result, Err(PairError::LostReceipt))),
            LateFault::Cancel => {
                assert!(matches!(result, Err(PairError::Cancelled)));
                assert!(cancelled.load(Ordering::Acquire));
            }
        }
        assert_eq!(used(&host.0), baseline);
    }
}

#[test]
fn sealed_bf16_public_tile_matches_integer_oracle_and_retires_on_fault() {
    let (host, ordinals) = seal();
    let reader = host.0.claim_reader().unwrap();
    let q = Bf16Projection::bind(&reader, [2; 32], RawGraph::Prefill, ordinals[0]).unwrap();
    let origin = q.tile_pin(0).unwrap();
    let wrong_tile = q.tile_pin(1).unwrap();
    let oracle_weight = |row, column| {
        let bf16 = f32::from_bits(u32::from(weight(row, column)) << 16);
        (bf16 * 256.0).round_ties_even() as i128
    };
    let tile = q.read_tile(origin).unwrap();
    for (index, &actual) in tile.numeric().1.iter().enumerate() {
        assert_eq!(
            i128::from(actual),
            oracle_weight(index / DIMENSION, index % DIMENSION)
        );
    }
    drop(tile);
    drop(q);
    let baseline = used(&host.0);
    let permutation = std::array::from_fn(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&permutation, &ones);
    let pins = codes.pins().unwrap();
    let run = |lock, operation, pin| {
        qualify_bf16_prefill_tile(
            &reader,
            lock,
            operation,
            pin,
            pins,
            codes,
            &AtomicBool::new(false),
        )
    };
    for (lock, operation, pin) in [
        ([3; 32], ordinals[0], origin),
        ([2; 32], ordinals[1], origin),
        ([2; 32], ordinals[0], wrong_tile),
    ] {
        assert!(run(lock, operation, pin).is_err());
        assert_eq!(used(&host.0), baseline);
    }
    let result = run([2; 32], ordinals[0], origin).unwrap();
    let patterns: [[i128; 7]; 2] = [[-3, -2, -1, 0, 1, 2, 3], [-2, 1, -3, 0, 3, -1, 2]];
    for (dots, pattern) in result.dots().iter().zip(patterns) {
        for (row, &actual) in dots.iter().enumerate() {
            let expected: i128 = (0..DIMENSION)
                .map(|column| oracle_weight(row, column) * pattern[column % pattern.len()])
                .sum();
            assert_eq!(i128::from(actual), expected);
        }
    }
    drop(result);
    assert_eq!(used(&host.0), baseline);

    for fault in [
        LateFault::Reply(ReplyFault::Auxiliary),
        LateFault::Reply(ReplyFault::SwapSlots),
        LateFault::LostReceipt,
        LateFault::Cancel,
    ] {
        let cancelled = AtomicBool::new(false);
        let result = run_bf16_prefill_tile(
            &reader,
            [2; 32],
            ordinals[0],
            origin,
            pins,
            codes,
            &cancelled,
            Some(fault),
        );
        match fault {
            LateFault::Reply(ReplyFault::Auxiliary) => {
                assert!(matches!(
                    result,
                    Err(PairError::Capsule(CapsuleError::Rejected))
                ));
            }
            LateFault::Reply(_) => {
                assert!(matches!(
                    result,
                    Err(PairError::Capsule(CapsuleError::Binding))
                ));
            }
            LateFault::LostReceipt => assert!(matches!(result, Err(PairError::LostReceipt))),
            LateFault::Cancel => assert!(matches!(result, Err(PairError::Cancelled))),
        }
        assert_eq!(used(&host.0), baseline);
    }
}

#[test]
fn sealed_bf16_public_tile_refuses_wrap_without_releasing_dots() {
    // Each Q8 weight fits the signed field lift, but its product with a
    // magnitude-three input does not. Full source eligibility still passes.
    let (host, ordinals) = seal_with_q(|_, _| 0x4a00);
    let reader = host.0.claim_reader().unwrap();
    let q = Bf16Projection::bind(&reader, [2; 32], RawGraph::Prefill, ordinals[0]).unwrap();
    let origin = q.tile_pin(0).unwrap();
    drop(q);
    let baseline = used(&host.0);
    let permutation = std::array::from_fn(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&permutation, &ones);
    assert!(matches!(
        qualify_bf16_prefill_tile(
            &reader,
            [2; 32],
            ordinals[0],
            origin,
            codes.pins().unwrap(),
            codes,
            &AtomicBool::new(false),
        ),
        Err(PairError::NoWrap)
    ));
    assert_eq!(used(&host.0), baseline);
}

#[test]
fn sealed_bf16_q_refuses_foreign_reader_phase_operation_and_tile() {
    let (host, ordinals) = seal();
    let norm = accepted_norm(&host);
    let reader = norm.reader();
    let q = Bf16Projection::bind(reader, [2; 32], RawGraph::Prefill, ordinals[0]).unwrap();
    let o = Bf16Projection::bind(reader, [2; 32], RawGraph::Prefill, ordinals[3]).unwrap();
    let decode_ordinal = reader
        .inspect_idle()
        .unwrap()
        .parts()
        .final_custody
        .original
        .plan()
        .decode
        .operations
        .iter()
        .position(|op| op.operator == ModelOperator::Linear)
        .unwrap();
    let decode = Bf16Projection::bind(reader, [2; 32], RawGraph::Decode, decode_ordinal).unwrap();
    let (foreign_host, foreign_ordinals) = seal();
    let foreign_norm = accepted_norm(&foreign_host);
    let foreign = Bf16Projection::bind(
        foreign_norm.reader(),
        [2; 32],
        RawGraph::Prefill,
        foreign_ordinals[0],
    )
    .unwrap();
    let permutation = std::array::from_fn(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&permutation, &ones);
    let pins = codes.pins().unwrap();
    let origin = q.tile_pin(0).unwrap();
    let baseline = used(&host.0);
    assert_eq!(foreign.tile_pin(0).unwrap(), origin);
    for source in [&o, &decode, &foreign] {
        assert!(matches!(
            Bf16ProjectionRequest::<SIDE>::admit(
                source,
                source.tile_pin(0).unwrap(),
                &norm,
                [2; 32],
                pins,
                codes
            ),
            Err(PairError::Source(Error::Binding))
        ));
    }
    for pin in [
        q.tile_pin(1).unwrap(),
        o.tile_pin(0).unwrap(),
        decode.tile_pin(0).unwrap(),
    ] {
        assert!(matches!(
            Bf16ProjectionRequest::<SIDE>::admit(&q, pin, &norm, [2; 32], pins, codes),
            Err(PairError::Capsule(CapsuleError::Binding))
        ));
    }
    assert!(matches!(
        Bf16ProjectionRequest::<SIDE>::admit(&q, origin, &norm, [3; 32], pins, codes),
        Err(PairError::Source(Error::Binding))
    ));
    assert_eq!(used(&host.0), baseline);
}

#[test]
fn sealed_bf16_q_late_faults_release_nothing_and_retire_projection_charges() {
    for fault in [
        LateFault::Reply(ReplyFault::Auxiliary),
        LateFault::Reply(ReplyFault::SwapSlots),
        LateFault::LostReceipt,
        LateFault::Cancel,
    ] {
        let (host, ordinals) = seal();
        let norm = accepted_norm(&host);
        let baseline = used(&host.0);
        let q =
            Bf16Projection::bind(norm.reader(), [2; 32], RawGraph::Prefill, ordinals[0]).unwrap();
        let bound = used(&host.0);
        let permutation = std::array::from_fn(|i| i as u32);
        let ones = [1; SECONDARY_LENGTH];
        let codes = identity_codes(&permutation, &ones);
        let mut request = Bf16ProjectionRequest::<SIDE>::admit(
            &q,
            q.tile_pin(0).unwrap(),
            &norm,
            [2; 32],
            codes.pins().unwrap(),
            codes,
        )
        .unwrap();
        request.late_fault = Some(fault);
        let cancelled = AtomicBool::new(false);
        let result = request.run(&cancelled);
        match fault {
            LateFault::Reply(ReplyFault::Auxiliary) => assert!(matches!(
                &result,
                Err(PairError::Capsule(CapsuleError::Rejected))
            )),
            LateFault::Reply(_) => assert!(matches!(
                &result,
                Err(PairError::Capsule(CapsuleError::Binding))
            )),
            LateFault::LostReceipt => assert!(matches!(&result, Err(PairError::LostReceipt))),
            LateFault::Cancel => {
                assert!(matches!(&result, Err(PairError::Cancelled)));
                assert!(cancelled.load(Ordering::Acquire));
            }
        }
        assert_eq!(used(&host.0), bound);
        drop(result);
        drop(q);
        assert_eq!(used(&host.0), baseline);
    }
}

#[test]
fn lost_bf16_pair_receipt_cannot_finish_another_attempt_or_session() {
    let permutation = std::array::from_fn(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&permutation, &ones);
    let plan = AllocationPlan::bounded().unwrap();
    let (mut client, mut server, original) = split_pair(plan, [1; 32], codes, &[0; WORDS]).unwrap();
    let (mut foreign, mut foreign_server, other) =
        split_pair(plan, [2; 32], codes, &[0; WORDS]).unwrap();
    assert_eq!(original, other);
    assert_ne!(client.session_id(), foreign.session_id());
    let input = [1; DIMENSION];
    let issue = |client: &mut Client, server: &mut Server| {
        let (batch, requests) = client.issue_batch([&input, &input]).unwrap();
        let first = server.evaluate(requests[0].view()).unwrap();
        let last = server.evaluate(requests[1].view()).unwrap();
        let (pending, challenge) = client
            .begin_verification(batch, &[first.view(), last.view()])
            .unwrap();
        (pending, server.project(challenge.view()).unwrap())
    };
    let (lost, stale) = issue(&mut client, &mut server);
    drop(lost);
    let (pending, _) = issue(&mut foreign, &mut foreign_server);
    assert!(matches!(
        foreign.finish_batch(pending, stale.view()),
        Err(CapsuleError::Binding)
    ));
    let (pending, _) = issue(&mut client, &mut server);
    assert!(matches!(
        client.finish_batch(pending, stale.view()),
        Err(CapsuleError::Binding)
    ));
    assert_eq!(client.attempts_issued(), 2);
    assert_eq!(foreign.attempts_issued(), 1);
}
