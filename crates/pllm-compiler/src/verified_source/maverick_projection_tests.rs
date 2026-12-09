use super::super::super::super::{
    tests::{leave_reader_work, pay_sibling},
    RAW_WINDOW_WORK, READ_BOOTSTRAP_WORK,
};
use super::super::super::tests::{d32_fixture, oracle_bf16, oracle_q8, seal_fixture};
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
