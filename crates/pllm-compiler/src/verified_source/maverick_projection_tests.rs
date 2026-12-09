use super::super::super::super::{raw_clear_producer, PrivateSourceInstance, RawGraph, RawHost};
use super::super::super::super::{
    tests::{leave_reader_work, pay_sibling},
    RAW_WINDOW_WORK, READ_BOOTSTRAP_WORK,
};
use super::super::super::tests::{d32_fixture, oracle_bf16, oracle_q8, seal_fixture, Host};
use super::super::super::TILE_WORK;
use super::super::super::{join_layer, MAX_PROGRAM_BYTES};
use super::*;

const BANDS: usize = SIDE / DIMENSION;
pub(super) const ACCEPTED_TOKENS: [u64; POSITIONS] = [1, 2, 4, 5, 7, 8, 10, 11];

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
    let admit = |expected, input| {
        ProjectionRequest::<SIDE, SIDE>::admit(&source, expected, pins, codes, input)
    };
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

    let grid = bound_grid::<SIDE, SIDE>(source.0.shape(), &source.1).unwrap();
    let (bytes, work) = quote::<SIDE, SIDE>(AllocationPlan::bounded().unwrap(), grid).unwrap();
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
    swapped.prepared.tiles.swap(0, 1);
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
    let source_work = MAX_TILES as u64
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
fn root_horizon_cannot_reissue_ordinals_or_extend_past_grid() {
    for limit in [32, MAX_PROJECTION_ATTEMPTS, 128] {
        let mut horizon = AttemptHorizon { next: 0, limit };
        for ordinal in 0..limit {
            assert_eq!(horizon.burn(ordinal + 1), Err(CapsuleError::Binding));
            assert_eq!(horizon.burn(ordinal), Ok(()));
        }
        assert_eq!(horizon.next, limit);
        assert_eq!(horizon.burn(limit), Err(CapsuleError::Attempts));
        assert_eq!(horizon.burn(0), Err(CapsuleError::Attempts));
    }
}

fn seal_norm_fixture() -> (Host, Vec<usize>) {
    seal_distinct_norm_fixture(false)
}

pub(super) fn seal_distinct_norm_fixture(distinct_qkv: bool) -> (Host, Vec<usize>) {
    let (mut fixture, config) = d32_fixture();
    let shard_len = fixture.files[2].1.len();
    let seed = fixture.seed.as_mut().unwrap();
    seed.admit_collection(
        0,
        seed.collection_charge.payload_bytes(),
        (shard_len
            + 128
            + if distinct_qkv {
                WIDTH_FOR_FIXTURE + 128 * SIDE
            } else {
                0
            }) as u64,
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
    if distinct_qkv {
        let target = |name| {
            fixture
                .tensors
                .iter()
                .find(|tensor| tensor.name == name)
                .unwrap()
        };
        let k_gamma = target("model.layers.0.self_attn.k_norm.weight");
        for word in (k_gamma.begin as usize..k_gamma.end as usize).step_by(2) {
            shard[data + word + 1] ^= 0x80;
        }
        let v = target("model.layers.0.self_attn.v_proj.weight");
        for byte in &mut shard[data + v.begin as usize..data + v.end as usize] {
            *byte ^= 0x80;
        }
    }
    fixture.hashes[2] = Sha256::digest(shard).into();
    seal_fixture(fixture, &config)
}

const WIDTH_FOR_FIXTURE: usize = 128;

pub(super) fn accepted_norm(host: &Host) -> RawFirstNormActivation {
    let input = host
        .0
        .claim_reader()
        .unwrap()
        .admit_tokens(RawGraph::Prefill, &ACCEPTED_TOKENS)
        .unwrap();
    PrivateSourceInstance::new(input)
        .token_lookup()
        .unwrap()
        .first_bf16_norm()
        .unwrap()
}

pub(super) fn identity_codes<'a>(
    indices: &'a [u32; SECONDARY_LENGTH],
    ones: &'a [u32; SECONDARY_LENGTH],
) -> PairCodes<'a> {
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
    PairCodes {
        privacy: [code(DIMENSION); 2],
        primary: code(DIMENSION),
        secondary: code(SECONDARY_DIMENSION),
    }
}

pub(super) fn used(host: &RawHost) -> usize {
    host.root
        .inspect_host()
        .unwrap()
        .parts()
        .final_custody
        .root
        .budget()
        .used_bytes()
}

pub(super) fn fixture_norm_words(token: usize) -> [u16; SIDE] {
    let gamma = fixture_gamma::<SIDE>();
    let input = std::array::from_fn(|col| {
        gamma[(token * SIDE + col) % 6] ^ (u16::from(token >= 3 && col == token) << 15)
    });
    oracle_norm(&input, &gamma)
}

pub(super) fn oracle_norm<const WIDTH: usize>(
    input: &[u16; WIDTH],
    gamma: &[u16; WIDTH],
) -> [u16; WIDTH] {
    let promote = |word: u16| f32::from_bits(u32::from(word) << 16);
    let cast = |x: f32| {
        let bits = x.to_bits();
        let hi = bits >> 16;
        let tail = bits & 0xffff;
        (hi + u32::from(tail > 0x8000 || (tail == 0x8000 && hi % 2 == 1))) as u16
    };
    let sum = input
        .iter()
        .fold(0f32, |sum, &x| sum + promote(x) * promote(x));
    let adjusted = sum / WIDTH as f32 + 1e-6f32;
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
    std::array::from_fn(|col| cast(promote(cast(promote(input[col]) * inv)) * promote(gamma[col])))
}

pub(super) fn fixture_gamma<const WIDTH: usize>() -> [u16; WIDTH] {
    std::array::from_fn(|col| [0x3f80, 0x4000, 0x4080, 0x4100, 0x3f00, 0x3e80][col % 6])
}

pub(super) fn q8_word(word: u16) -> i64 {
    (f32::from_bits(u32::from(word) << 16) * 256.0).round_ties_even() as i64
}

#[test]
fn sealed_first_norm_matches_oracle_and_obeys_existing_q_admission() {
    let (host, ordinals) = seal_norm_fixture();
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
    assert!(norm.original_gamma_matches_for_tests(&host.0, &fixture_gamma::<SIDE>()));
    for (row, actual) in norm.words().chunks_exact(SIDE).enumerate() {
        assert_eq!(actual, &fixture_norm_words(row), "row {row}");
        for prior in norm.words()[..row * SIDE].chunks_exact(SIDE) {
            assert_ne!(prior, actual);
        }
    }
    let witness = fixture_norm_words(0).map(q8_word);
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
    let accepted_norm = accepted_norm(&foreign);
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
    let codes = identity_codes(&indices, &ones);
    let baseline = used(&host.0);
    assert!(matches!(
        ProjectionRequest::<SIDE, SIDE>::admit_from_first_norm(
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
    let accepted = ProjectionRequest::<SIDE, SIDE>::admit_from_first_norm(
        &foreign_q,
        foreign_q.tile_pin(0, 0),
        codes.pins().unwrap(),
        codes,
        &accepted_norm,
    )
    .unwrap()
    .run()
    .unwrap();
    for (pos, token) in ACCEPTED_TOKENS.into_iter().enumerate() {
        let input = fixture_norm_words(token as usize).map(q8_word);
        assert!(
            input.iter().map(|word| word.unsigned_abs()).max().unwrap() * max_l1 <= CENTERED_LIMIT
        );
        for row in 0..SIDE {
            let exact = (0..SIDE).map(|col| oracle_q8(row, col) * input[col]).sum();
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

#[test]
fn sealed_rectangular_k_matches_dense_oracle_and_releases_only_after_all_pairs() {
    const ROWS: usize = 128;
    const COLS: usize = SIDE;
    let (host, ordinals) = seal_norm_fixture();
    let norm = accepted_norm(&host);
    let reader = norm.reader();
    let catalog = join_layer(reader, [2; 32], 0, &ordinals[..7]).unwrap();
    let k = catalog.fp8_projection(ordinals[1]).unwrap();
    let origin = k.tile_pin(0, 0);
    let grid = bound_grid::<ROWS, COLS>(k.0.shape(), &k.1).unwrap();
    assert_eq!(
        (grid.tile_count(), grid.batch_count(), grid.claim_count()),
        (8, 32, Ok(64))
    );
    let indices = std::array::from_fn(|i| i as u32);
    let ones = [1; SECONDARY_LENGTH];
    let codes = identity_codes(&indices, &ones);
    let pins = codes.pins().unwrap();
    let baseline = used(&host.0);
    assert!(matches!(
        ProjectionRequest::<COLS, ROWS>::admit(&k, origin, pins, codes, &[[0; ROWS]; POSITIONS]),
        Err(PairError::Source(Error::Shape))
    ));
    let mut partial = k.1;
    partial.rows -= 1;
    assert!(matches!(
        bound_grid::<{ ROWS - 1 }, COLS>([ROWS - 1, COLS], &partial),
        Err(PairError::Source(Error::Shape))
    ));
    let admit =
        || ProjectionRequest::<ROWS, COLS>::admit_from_first_norm(&k, origin, pins, codes, &norm);
    let (bytes, work) = quote::<ROWS, COLS>(AllocationPlan::bounded().unwrap(), grid).unwrap();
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
        assert_eq!(request.horizon.limit, 32);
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
    let max_l1 = (0..ROWS)
        .map(|row| {
            (0..COLS)
                .map(|col| oracle_q8(row, col).unsigned_abs())
                .sum::<u64>()
        })
        .max()
        .unwrap();
    for (pos, token) in ACCEPTED_TOKENS.into_iter().enumerate() {
        let words = fixture_norm_words(token as usize);
        assert_eq!(&norm.words()[pos * COLS..][..COLS], &words);
        let q8 = words.map(q8_word);
        let max_input = q8.iter().map(|word| word.unsigned_abs()).max().unwrap();
        assert!(max_input * max_l1 <= CENTERED_LIMIT);
        for row in 0..ROWS {
            let exact = (0..COLS).map(|col| oracle_q8(row, col) * q8[col]).sum();
            assert_eq!(
                output.values()[pos][row],
                oracle_bf16(exact),
                "token {token}, K row {row}"
            );
        }
    }
    drop(output);
    assert_eq!(used(&host.0), baseline);

    let source_work = grid.tile_count()
        * (128 + TILE_WORK + DIMENSION as u64 * (READ_BOOTSTRAP_WORK + RAW_WINDOW_WORK));
    // The normalized entry point also charges the semantic edge lookup.
    // Test the same projection owner's exact work boundary via its raw-word entry.
    let sibling = leave_reader_work(&host.0, work + source_work, true);
    let inputs = ACCEPTED_TOKENS.map(|token| fixture_norm_words(token as usize));
    assert!(matches!(
        ProjectionRequest::<ROWS, COLS>::admit(&k, origin, pins, codes, &inputs),
        Err(PairError::Source(Error::Bounds))
    ));
    assert!(pay_sibling(&host.0, &sibling, 0).is_err());
    drop(sibling);
    assert_eq!(used(&host.0), baseline);
}
