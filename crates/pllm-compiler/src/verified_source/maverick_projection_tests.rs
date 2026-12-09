use super::super::super::super::{raw_clear_producer, PrivateSourceInstance, RawGraph, RawHost};
use super::super::super::super::{
    tests::{leave_reader_work, pay_sibling},
    RAW_WINDOW_WORK, READ_BOOTSTRAP_WORK,
};
use super::super::super::tests::{d32_fixture, oracle_bf16, oracle_q8, seal_fixture, Host};
use super::super::super::TILE_WORK;
use super::super::super::{join_layer, MAX_PROGRAM_BYTES};
use super::*;

#[test]
fn projection_eight_positions_match_dense_oracle_and_final_fault_releases_nothing() {
    let (fixture, config) = d32_fixture();
    let (host, ordinals) = seal_fixture(fixture, &config);
    let reader = host.0.claim_reader().unwrap();
    let catalog = join_layer(&reader, [2; 32], 0, &ordinals[..7]).unwrap();
    let source = catalog.fp8_projection(ordinals[0]).unwrap();
    let origin = source.tile_pin(0, 0);
    let identity = std::array::from_fn::<_, SECONDARY_LENGTH, _>(|i| i as u32);
    let scales = [1, 2, 3, 4].map(|scale| [scale; SECONDARY_LENGTH]);
    let description = |dimension, index: usize| {
        let length = dimension * pllm_core::maverick_batch::REPEAT;
        CodeDescription {
            field: FIELD,
            dimension,
            first_permutation: &identity[..length],
            second_permutation: &identity[..length],
            first_scale: &scales[index][..length],
            second_scale: &scales[0][..length],
        }
    };
    let codes = PairCodes {
        privacy: [description(DIMENSION, 0), description(DIMENSION, 1)],
        primary: description(DIMENSION, 2),
        secondary: description(SECONDARY_DIMENSION, 3),
    };
    let pins = codes.pins().unwrap();
    let index = |pos, column| (column * (2 * pos + 1) + pos) % 11;
    let inputs = std::array::from_fn(|pos| {
        std::array::from_fn(|col| {
            [
                0x3f80, 0x3f00, 0xbf40, 0x3e80, 0x0000, 0xbf00, 0x3fc0, 0x3e00, 0xbf80, 0x3f40,
                0xbe80,
            ][index(pos, col)]
        })
    });
    let input_q8 =
        |pos, col| [256, 128, -192, 64, 0, -128, 384, 32, -256, 192, -64][index(pos, col)];
    let admit = |expected, input| ProjectionRequest::admit(&source, expected, pins, codes, input);
    let used = || {
        host.0
            .root
            .inspect_host()
            .unwrap()
            .parts()
            .final_custody
            .root
            .budget()
            .used_bytes()
    };
    let baseline = used();
    assert!(matches!(
        admit(source.tile_pin(0, DIMENSION), &inputs),
        Err(PairError::Capsule(CapsuleError::Binding))
    ));
    let other_origin = catalog.fp8_projection(ordinals[3]).unwrap().tile_pin(0, 0);
    assert!(matches!(
        admit(other_origin, &inputs),
        Err(PairError::Capsule(CapsuleError::Binding))
    ));

    let (bytes, work) = quote(AllocationPlan::bounded().unwrap()).unwrap();
    let blocker = {
        let inspection = reader.inspect_idle().unwrap();
        let parts = inspection.parts();
        let pad = MAX_PROGRAM_BYTES + 1 - baseline - bytes - 2 * size_of::<OwnedExternalCharge>();
        parts.final_custody.root.charge_external(pad).unwrap()
    };
    assert_eq!(
        used() + bytes + size_of::<OwnedExternalCharge>(),
        MAX_PROGRAM_BYTES + 1
    );
    assert!(matches!(
        admit(origin, &inputs),
        Err(PairError::Source(Error::Bounds))
    ));
    drop(blocker);
    assert_eq!(used(), baseline);

    // A value whose maximum absolute activation conservatively fits every
    // one-tile row bound, but not at least one full row's bound.
    let rejected = [[0x4180; SIDE]; POSITIONS]; // 16 -> 4096 in Q8
    let max_tile_l1 = (0..SIDE)
        .flat_map(|row| {
            (0..BANDS).map(move |band| {
                (0..DIMENSION)
                    .map(|column| oracle_q8(row, band * DIMENSION + column).unsigned_abs())
                    .sum::<u64>()
            })
        })
        .max()
        .unwrap();
    let max_row_l1 = (0..SIDE)
        .map(|row| {
            (0..SIDE)
                .map(|col| oracle_q8(row, col).unsigned_abs())
                .sum::<u64>()
        })
        .max()
        .unwrap();
    assert!(max_tile_l1 * 4096 <= CENTERED_LIMIT);
    assert!(max_row_l1 * 4096 > CENTERED_LIMIT);
    assert!(matches!(admit(origin, &rejected), Err(PairError::NoWrap)));
    assert_eq!(used(), baseline);

    let mut swapped = admit(origin, &inputs).unwrap();
    swapped.tiles.swap(0, 1);
    assert!(matches!(
        swapped.run(),
        Err(PairError::Capsule(CapsuleError::Binding))
    ));
    for fault in [ReplyFault::Original, ReplyFault::Auxiliary] {
        let mut request = admit(origin, &inputs).unwrap();
        assert_eq!(used(), baseline + bytes + size_of::<OwnedExternalCharge>());
        request.final_fault = Some(fault);
        assert!(matches!(
            request.run(),
            Err(PairError::Capsule(CapsuleError::Rejected))
        ));
        assert_eq!(used(), baseline);
    }
    let result = admit(origin, &inputs).unwrap().run().unwrap();
    for pos in 0..POSITIONS {
        for prior in 0..pos {
            assert_ne!(inputs[pos], inputs[prior]);
            assert_ne!(result.values()[pos], result.values()[prior]);
        }
        for row in 0..SIDE {
            let exact: i64 = (0..SIDE)
                .map(|col| oracle_q8(row, col) * input_q8(pos, col))
                .sum();
            assert_eq!(
                result.values()[pos][row],
                oracle_bf16(exact),
                "position {pos}, row {row}"
            );
        }
    }
    drop(result);
    assert_eq!(used(), baseline);

    // Leave the shared ledger one unit short of the final source read.
    // Its failure must leave no admitted request capable of issuing pairs.
    let source_work = TILES as u64
        * (128 + TILE_WORK + DIMENSION as u64 * (READ_BOOTSTRAP_WORK + RAW_WINDOW_WORK));
    let sibling = leave_reader_work(&host.0, work + source_work, true);
    assert!(matches!(
        admit(origin, &inputs),
        Err(PairError::Source(Error::Bounds))
    ));
    assert!(pay_sibling(&host.0, &sibling, 0).is_err());
    drop(sibling);
    assert_eq!(used(), baseline);
}

#[test]
fn root_horizon_cannot_reissue_ordinals_or_extend_past_sixty_four() {
    let mut horizon = AttemptHorizon { next: 0 };
    for ordinal in 0..ATTEMPTS {
        assert_eq!(horizon.burn(ordinal + 1), Err(CapsuleError::Binding));
        assert_eq!(horizon.burn(ordinal), Ok(()));
    }
    assert_eq!(horizon.next, 64);
    assert_eq!(horizon.burn(64), Err(CapsuleError::Attempts));
    assert_eq!(horizon.burn(0), Err(CapsuleError::Attempts));
}

fn seal_norm_fixture() -> (Host, Vec<usize>) {
    let (mut fixture, config) = d32_fixture();
    let shard_len = fixture.files[2].1.len();
    let seed = fixture.seed.as_mut().unwrap();
    seed.admit_collection(
        0,
        seed.collection_charge.payload_bytes(),
        (shard_len + 128) as u64,
    )
    .unwrap();
    let embedding = fixture
        .tensors
        .iter()
        .find(|tensor| tensor.name == "model.embed_tokens.weight")
        .unwrap();
    let shard = &mut fixture.files[2].1;
    let data = 8 + u64::from_le_bytes(shard[..8].try_into().unwrap()) as usize;
    // The generated rows repeat after three phases. Distinguish the later
    // rows before sealing by changing one sign; keep the reviewed token 0.
    for row in 3..12 {
        shard[data + embedding.begin as usize + 2 * (row * SIDE + row) + 1] ^= 0x80;
    }
    fixture.hashes[2] = Sha256::digest(shard).into();
    seal_fixture(fixture, &config)
}

#[test]
fn sealed_first_norm_matches_oracle_and_obeys_existing_q_admission() {
    let (host, ordinals) = seal_norm_fixture();
    let used = |host: &RawHost| {
        host.root
            .inspect_host()
            .unwrap()
            .parts()
            .final_custody
            .root
            .budget()
            .used_bytes()
    };
    let reader = host.0.claim_reader().unwrap();
    // Claim controls remain rooted until host retirement.
    let initial = used(&host.0);
    let input = reader
        .admit_tokens(RawGraph::Prefill, &[0, 1, 2, 3, 4, 5, 6, 7])
        .unwrap();
    let lookup = PrivateSourceInstance::new(input).token_lookup().unwrap();
    let before = used(&host.0);
    let norm_counts = || {
        (
            raw_clear_producer::NORM_READS.with(|n| n.get()),
            raw_clear_producer::NORM_FACTORIES.with(|n| n.get()),
        )
    };
    let (reads, factories) = norm_counts();
    let norm = lookup.first_bf16_norm().unwrap();
    assert_eq!(norm.shape(), [1, POSITIONS, SIDE]);
    assert_eq!(norm.words().len(), POSITIONS * SIDE);
    assert_eq!(norm_counts(), (reads + 2, factories + 1)); // one header and one gamma window
    assert!(used(&host.0) - before >= (SIDE + POSITIONS * SIDE) * size_of::<u16>());
    norm.check_source(&host.0).unwrap();
    let promote = |word: u16| f32::from_bits(u32::from(word) << 16);
    let gamma = std::array::from_fn::<_, SIDE, _>(|col| {
        [0x3f80, 0x4000, 0x4080, 0x4100, 0x3f00, 0x3e80][col % 6]
    });
    assert!(norm.original_gamma_matches_for_tests(&host.0, &gamma));
    let cast = |x: f32| {
        let bits = x.to_bits();
        let hi = bits >> 16;
        let tail = bits & 0xffff;
        (hi + u32::from(tail > 0x8000 || (tail == 0x8000 && hi % 2 == 1))) as u16
    };
    let mut phase_q8 = [[0i64; SIDE]; 3];
    for (row, actual) in norm.words().chunks_exact(SIDE).enumerate() {
        let input = std::array::from_fn::<_, SIDE, _>(|col| {
            let word = gamma[(row * SIDE + col) % 6];
            promote(word ^ (u16::from(row >= 3 && col == row) << 15))
        });
        let sum = input.iter().fold(0f32, |sum, &x| sum + x * x);
        let adjusted = sum / SIDE as f32 + 1e-6f32;
        let inv = (1.0 / f64::from(adjusted).sqrt()) as f32;
        // Certify the proposed single RN32 rounding with exact dyadics:
        // adjusted * each squared midpoint straddles 1. Midpoints here
        // have a 25-bit significand; the product fits in 74 bits.
        let sig = |x: f32| u128::from((x.to_bits() & 0x7fffff) | 0x800000);
        let exp = |x: f32| ((x.to_bits() >> 23) & 255) as i32 - 150;
        for neighbor in [inv.to_bits() - 1, inv.to_bits() + 1] {
            let neighbor = f32::from_bits(neighbor);
            assert_eq!(exp(neighbor), exp(inv));
            let midpoint = sig(inv) + sig(neighbor);
            let product = sig(adjusted) * midpoint * midpoint;
            let one = 1u128 << -(exp(adjusted) + 2 * (exp(inv) - 1));
            assert_eq!(product.cmp(&one), neighbor.partial_cmp(&inv).unwrap());
        }
        for col in 0..SIDE {
            let expected = cast(promote(cast(input[col] * inv)) * promote(gamma[col]));
            assert_eq!(actual[col], expected, "row {row}, column {col}");
            if row < 3 {
                phase_q8[row][col] = (promote(expected) * 256.0).round_ties_even() as i64;
            }
        }
        for prior in norm.words()[..row * SIDE].chunks_exact(SIDE) {
            assert_ne!(prior, actual);
        }
    }
    let witness = &phase_q8[0];
    let max_input = witness
        .iter()
        .map(|&word| word.unsigned_abs())
        .max()
        .unwrap();
    let row_max = |factor: &dyn Fn(usize) -> u64| {
        (0..SIDE)
            .map(|row| {
                (0..SIDE)
                    .map(|col| oracle_q8(row, col).unsigned_abs() * factor(col))
                    .sum::<u64>()
            })
            .max()
            .unwrap()
    };
    let max_l1 = row_max(&|_| 1);
    let exact = row_max(&|col| witness[col].unsigned_abs());
    assert_eq!((max_input, max_l1, exact), (4320, 283080, 324534030));
    assert_eq!(max_input * max_l1, 1222905600);
    assert_eq!(CENTERED_LIMIT, 1006632960);

    let catalog = join_layer(norm.reader(), [2; 32], 0, &ordinals[..7]).unwrap();
    let (foreign, foreign_ordinals) = seal_norm_fixture();
    let accepted_tokens = [1, 2, 4, 5, 7, 8, 10, 11];
    let accepted_input = foreign
        .0
        .claim_reader()
        .unwrap()
        .admit_tokens(RawGraph::Prefill, &accepted_tokens)
        .unwrap();
    let accepted_norm = PrivateSourceInstance::new(accepted_input)
        .token_lookup()
        .unwrap()
        .first_bf16_norm()
        .unwrap();
    let foreign_catalog =
        join_layer(accepted_norm.reader(), [2; 32], 0, &foreign_ordinals[..7]).unwrap();
    let foreign_q = foreign_catalog.fp8_projection(foreign_ordinals[0]).unwrap();
    assert!(matches!(
        norm.words_for_linear(&foreign_q.0),
        Err(Error::Binding)
    ));
    let out = catalog.fp8_projection(ordinals[3]).unwrap();
    assert!(matches!(norm.words_for_linear(&out.0), Err(Error::Binding)));

    let q = catalog.fp8_projection(ordinals[0]).unwrap();
    let indices = std::array::from_fn::<_, SECONDARY_LENGTH, _>(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let code = |dimension| {
        let len = dimension * pllm_core::maverick_batch::REPEAT;
        CodeDescription {
            field: FIELD,
            dimension,
            first_permutation: &indices[..len],
            second_permutation: &indices[..len],
            first_scale: &ones[..len],
            second_scale: &ones[..len],
        }
    };
    let codes = PairCodes {
        privacy: [code(DIMENSION); 2],
        primary: code(DIMENSION),
        secondary: code(SECONDARY_DIMENSION),
    };
    let baseline = used(&host.0);
    assert!(matches!(
        ProjectionRequest::admit_from_first_norm(
            &q,
            q.tile_pin(0, 0),
            codes.pins().unwrap(),
            codes,
            &norm
        ),
        Err(PairError::NoWrap)
    )); // No request can reach PairProtocol::publish, which exists only in run.
    assert_eq!(used(&host.0), baseline);

    // These eight distinct source rows avoid phase 0; use the same gate, Q
    // coefficients and sealed gamma as the refused request.
    let accepted = ProjectionRequest::admit_from_first_norm(
        &foreign_q,
        foreign_q.tile_pin(0, 0),
        codes.pins().unwrap(),
        codes,
        &accepted_norm,
    )
    .unwrap()
    .run()
    .unwrap();
    for (pos, token) in accepted_tokens.into_iter().enumerate() {
        let token = token as usize;
        let input = phase_q8[token % 3];
        assert!(
            input.iter().map(|word| word.unsigned_abs()).max().unwrap() * max_l1 <= CENTERED_LIMIT
        );
        for row in 0..SIDE {
            let exact = (0..SIDE)
                .map(|col| {
                    let sign = if token >= 3 && col == token { -1 } else { 1 };
                    oracle_q8(row, col) * input[col] * sign
                })
                .sum();
            assert_eq!(
                accepted.values()[pos][row],
                oracle_bf16(exact),
                "token {token}, Q row {row}"
            );
        }
    }

    drop(q);
    drop(out);
    drop(catalog);
    drop(norm);
    assert_eq!(used(&host.0), initial);
}
