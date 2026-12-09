use super::super::tests::{d32_fixture, oracle_q8, seal_fixture};
use super::super::{join_layer, CapsuleGrid, MAX_PROGRAM_BYTES};
use super::*;

#[test]
fn sealed_tile_pair_binds_source_and_codes_and_releases_only_after_protocol_2() {
    let (fixture, config) = d32_fixture();
    let (host, ordinals) = seal_fixture(fixture, &config);
    let reader = host.0.claim_reader().unwrap();
    let catalog = join_layer(&reader, [2; 32], 0, &ordinals[..7]).unwrap();
    let projection = catalog.fp8_projection(ordinals[0]).unwrap();
    let grid = CapsuleGrid::new(&projection.1).unwrap();
    assert_eq!(
        (
            grid.tile_count(),
            grid.batch_count(),
            grid.claim_count().unwrap()
        ),
        (16, 64, 128)
    );
    let (tile, positions) = grid.batch(40).unwrap();
    assert_eq!((tile.row, tile.column, positions), (128, 128, [0, 1]));
    let row = tile.row as usize;
    let column = tile.column as usize;
    let pin = projection.tile_pin(row, column);

    // Structurally valid and deterministic public descriptors, with distinct
    // role pins. These fixture codes make no sampling or distance claim.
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
    let charged_bytes = || {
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
    let baseline = charged_bytes();
    assert!((0..DIMENSION).any(|j| oracle_q8(row, column + j) != oracle_q8(row, j)));
    assert!(matches!(
        projection
            .tile(row, 0)
            .unwrap()
            .publish_pair(pin, pins, codes),
        Err(PairError::Capsule(CapsuleError::Binding))
    ));
    assert_eq!(charged_bytes(), baseline);
    assert!(matches!(
        projection.tile(row, column).unwrap().publish_pair(
            pin,
            pins,
            PairCodes {
                primary: codes.privacy[0],
                ..codes
            }
        ),
        Err(PairError::Capsule(CapsuleError::Binding))
    ));
    assert_eq!(charged_bytes(), baseline);
    assert!(matches!(
        projection.tile(row, column).unwrap().publish_pair(
            pin,
            pins,
            PairCodes {
                secondary: description(SECONDARY_DIMENSION, 0),
                ..codes
            }
        ),
        Err(PairError::Capsule(CapsuleError::Binding))
    ));
    assert_eq!(charged_bytes(), baseline);

    let capsule_bytes = AllocationPlan::bounded().unwrap().planned_peak_bytes()
        + BRIDGE_BYTES
        + size_of::<OwnedExternalCharge>();
    let raw_tile = projection.tile(row, column).unwrap();
    let tile_live = charged_bytes() - baseline;
    let blocker = {
        let inspection = reader.inspect_idle().unwrap();
        let parts = inspection.parts();
        let root = &parts.final_custody.root;
        // Leave exactly one byte less than the capsule needs while the
        // charged raw tile is live. No allocation or publication is possible.
        let pad = MAX_PROGRAM_BYTES + 1
            - baseline
            - tile_live
            - capsule_bytes
            - size_of::<OwnedExternalCharge>();
        root.charge_external(pad).unwrap()
    };
    assert_eq!(charged_bytes() + capsule_bytes, MAX_PROGRAM_BYTES + 1);
    assert!(matches!(
        raw_tile.publish_pair(pin, pins, codes),
        Err(PairError::Source(Error::Bounds))
    ));
    drop(blocker);
    assert_eq!(charged_bytes(), baseline);

    let raw_tile = projection.tile(row, column).unwrap();
    let mut capsule = raw_tile.publish_pair(pin, pins, codes).unwrap();
    let covered = charged_bytes() - baseline;
    assert_eq!(covered, capsule_bytes);
    assert!(
        host.0
            .root
            .inspect_host()
            .unwrap()
            .parts()
            .final_custody
            .root
            .budget()
            .admitted_peak_bytes()
            >= baseline + tile_live + capsule_bytes
    );
    let binding = capsule.binding();
    assert_eq!(binding.tile, pin);
    assert_eq!(binding.codes, pins);
    assert_ne!(binding.algebra, pin.context(pins));
    assert_ne!(projection.tile_pin(row, 0).context(pins), pin.context(pins));

    let first: [u16; DIMENSION] = std::array::from_fn(|j| [0x3f80, 0x3f00, 0xbf40, 0x3e80][j % 4]);
    let second: [u16; DIMENSION] = std::array::from_fn(|j| [0xbf00, 0x3fc0, 0x3e00][j % 3]);
    let inputs = [&first, &second];
    let input_q8 = |slot, j| match slot {
        0 => [256, 128, -192, 64][j % 4],
        _ => [-128, 384, 32][j % 3],
    };
    for slot in 0..BATCH_SIZE {
        for i in 0..DIMENSION {
            let bound: u64 = (0..DIMENSION)
                .map(|j| (oracle_q8(row + i, column + j) * input_q8(slot, j)).unsigned_abs())
                .sum();
            assert!(bound <= CENTERED_LIMIT);
        }
    }
    let oversized = [0x4780; DIMENSION];
    assert!(matches!(
        capsule.verify_pair([&oversized, &second]),
        Err(PairError::NoWrap)
    ));
    assert_eq!(capsule.protocol.client.attempts_issued(), 0);

    for fault in [ReplyFault::Original, ReplyFault::Auxiliary] {
        capsule.protocol.fault = Some(fault);
        assert!(matches!(
            capsule.verify_pair(inputs),
            Err(PairError::Capsule(CapsuleError::Rejected))
        ));
        assert!(!capsule.protocol.client.has_live_window());
        assert_eq!(charged_bytes() - baseline, covered);
    }
    assert_eq!(capsule.protocol.client.attempts_issued(), 2);
    capsule.protocol.fault = None;
    {
        let accepted = capsule.verify_pair(inputs).unwrap();
        let outputs = accepted.accepted().outputs();
        assert_ne!(outputs[0].values(), outputs[1].values());
        for (slot, output) in outputs.iter().enumerate() {
            assert_eq!(output.header().publication, binding.algebra);
            assert_eq!(output.header().attempt, 2);
            assert_eq!(output.header().slot as usize, slot);
            assert_eq!(output.header().session, outputs[0].header().session);
            assert_ne!(output.header().session, pin.context(pins));
            for (i, &value) in output.values().iter().enumerate() {
                let exact: i64 = (0..DIMENSION)
                    .map(|j| oracle_q8(row + i, column + j) * input_q8(slot, j))
                    .sum();
                assert_eq!(
                    value,
                    exact.rem_euclid(i64::from(FIELD)) as u32,
                    "slot {slot}, row {i}"
                );
            }
        }
    }
    for _ in 3..MAX_ATTEMPTS {
        drop(capsule.verify_pair(inputs).unwrap());
    }
    assert!(matches!(
        capsule.verify_pair(inputs),
        Err(PairError::Capsule(CapsuleError::Attempts))
    ));
    drop(capsule);
    assert_eq!(charged_bytes(), baseline);
}
