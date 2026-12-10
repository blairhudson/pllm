use super::*;
use std::cell::Cell;

thread_local! {
    static PRODUCER_ENTRIES: Cell<usize> = const { Cell::new(0) };
}

pub(super) fn record_producer_entry() {
    PRODUCER_ENTRIES.with(|count| count.set(count.get() + 1));
}

pub(super) fn position() -> Position {
    Position {
        plan: [1; 32],
        request: [2; 32],
        session: [3; 32],
        operation: Sha256::digest(b"layer.1.input_norm").into(),
        first_tensor_index: 7,
        consumer: [5; 32],
        use_ordinal: 8,
    }
}

pub(super) fn pin(projection: &TiledProjection<'_>, position: Position) -> GeneratedEnergyPin {
    let source = Sha256::digest(b"fixture/generated-qwen2-norm").into();
    GeneratedEnergyPin {
        source,
        norm_site: position.operation,
        guard: GENERATED_ENERGY_GUARD,
        commitment: GeneratedEnergyPin::commitment(source, position.operation, projection).unwrap(),
    }
}

pub(super) fn budgets() -> [arithmetic::Budget; 3] {
    [(); 3].map(|_| arithmetic::Budget::new(64 << 20).unwrap())
}

#[test]
fn owned_generated_projection_tail_residual_and_retained_energy_match_oracle() {
    const Q24: i64 = 1 << 24;
    const LANES: usize = MAX_LANES + 1;
    let mut weights = vec![0; LANES * WIDTH];
    let mut gate = [0; LANES];
    let mut up = [0; LANES];
    // The generated signed-floor fixture from qwen_sigma_masked_projection.py,
    // zero-padded so its third input goes through a separate projection tile.
    gate[0] = Q24;
    gate[1] = -Q24 - 1;
    gate[MAX_LANES] = Q24 / 2;
    up[0] = Q24;
    up[1] = Q24 / 2;
    up[MAX_LANES] = -Q24 - 1;
    for i in 0..WIDTH {
        let sign = if i % 2 == 0 { 1i64 } else { -1 };
        weights[i * MAX_LANES] = (sign * 4096) as u64 & mask(N);
        weights[i * MAX_LANES + 1] = (sign * -2048) as u64 & mask(N);
        weights[WIDTH * MAX_LANES + i] = (sign * 3) as u64 & mask(N);
    }
    let residual: [i64; WIDTH] = std::array::from_fn(|i| [-4097, -1, 0, 4095, 4096][i % 5]);
    // Frozen ±13,396,236 Q24 dot products from the fixture's independent
    // Decimal LUT / integer projected_oracle. Floor and square in clear here.
    let expected: [i64; WIDTH] = std::array::from_fn(|i| {
        let projection = if i % 2 == 0 { 13_396_236 } else { -13_396_236 };
        (projection + residual[i]).div_euclid(4096)
    });
    let energy = 15_032 + expected.iter().map(|x| (x * x) as u64).sum::<u64>();
    let projection = TiledProjection::new(LANES, WIDTH, &weights, 6, 4).unwrap();
    let budgets = budgets();
    let position = position();
    let mut request = LocalGeneratedRequest::admit(
        position,
        &projection,
        pin(&projection, position),
        budgets.each_ref(),
    )
    .unwrap();
    let outputs = request.execute(&gate, &up, &residual).unwrap();
    assert!(matches!(
        request.execute(&gate, &up, &residual),
        Err(Error::Consumed)
    ));
    assert!(budgets.iter().all(|budget| budget.used_bytes() > 0));
    for evaluator in &outputs.evaluators {
        assert_eq!(
            evaluator.word.wrapping_sub(*outputs.dealer.mask) & (RING - 1),
            energy
        );
        let floors: Vec<_> = evaluator
            .floors
            .tiles
            .iter()
            .zip(&outputs.dealer.floors.tiles)
            .flat_map(|(values, masks)| values.values().iter().zip(masks.values()))
            .map(|(&value, &mask)| signed(value.wrapping_sub(mask) & (RING - 1), OUTPUT_BITS))
            .collect();
        assert_eq!(floors, expected);
    }
    drop(outputs);
    assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
}

#[test]
fn owned_generated_preflight_checks_actual_inputs_and_exact_ranges_without_producer_io() {
    let weights = [3; WIDTH];
    let projection = TiledProjection::new(1, WIDTH, &weights, 1, 1).unwrap();
    let position = position();
    let pin = pin(&projection, position);
    let budgets = budgets();
    let admit =
        || LocalGeneratedRequest::admit(position, &projection, pin, budgets.each_ref()).unwrap();
    let bound = 3 * 4096;
    let low = -(1i64 << 31) + bound;
    let high = (1i64 << 31) + 4095 - bound;
    assert!(projection
        .validate_energy_inputs(&[low; WIDTH], 15032)
        .is_ok());
    assert!(projection
        .validate_energy_inputs(&[high; WIDTH], 15032)
        .is_ok());
    for (gate, up, residual) in [
        (1 << 24, 0, low - 1),
        (0, -(1 << 24), high + 1),
        ((1 << 24) + 1, 0, 0),
        (0, -((1 << 24) + 1), 0),
        (0, 0, i64::MIN),
    ] {
        let mut request = admit();
        assert!(matches!(
            request.execute(&[gate], &[up], &[residual; WIDTH]),
            Err(Error::Domain)
        ));
        assert!(matches!(
            request.execute(&[0], &[0], &[0; WIDTH]),
            Err(Error::Consumed)
        ));
        assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
    }
    // This public projection fits signed ring40, but its envelope is exactly
    // the quarter ring even with zero residual, hence inadmissible.
    let large_weights = [1 << 26; WIDTH];
    let large = TiledProjection::new(1, WIDTH, &large_weights, 1, 1).unwrap();
    assert_eq!(
        large.validate_residual_floor(&[0; WIDTH]),
        Err(Error::Domain)
    );
    let tiny = arithmetic::Budget::new(4096).unwrap();
    let mut request = LocalGeneratedRequest::admit(
        position,
        &projection,
        pin,
        [&budgets[0], &tiny, &budgets[2]],
    )
    .unwrap();
    assert!(matches!(
        request.execute(&[0], &[0], &[0; WIDTH]),
        Err(Error::Resource)
    ));
    assert!(matches!(
        request.execute(&[0], &[0], &[0; WIDTH]),
        Err(Error::Consumed)
    ));
    assert_eq!(tiny.used_bytes(), 0);
    assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
    PRODUCER_ENTRIES.with(|count| assert_eq!(count.get(), 0));
}

#[test]
fn owned_generated_rejects_wrong_source_site_projection_position_role_and_issuance() {
    let projection = TiledProjection::new(1, WIDTH, &[1; WIDTH], 1, 1).unwrap();
    let other_projection = TiledProjection::new(1, WIDTH, &[2; WIDTH], 1, 1).unwrap();
    let position = position();
    let pin = pin(&projection, position);
    let budgets = budgets();
    for (position, projection, pin) in [
        (
            position,
            &projection,
            GeneratedEnergyPin {
                source: [9; 32],
                ..pin
            },
        ),
        (
            Position {
                operation: [9; 32],
                ..position
            },
            &projection,
            pin,
        ),
        (position, &other_projection, pin),
    ] {
        assert!(matches!(
            LocalGeneratedRequest::admit(position, projection, pin, budgets.each_ref()),
            Err(Error::Context)
        ));
    }
    let admit = |position| {
        LocalGeneratedRequest::admit(position, &projection, pin, budgets.each_ref())
            .unwrap()
            .0
            .unwrap()
    };
    let mut attempt = admit(position);
    let other = admit(position);
    assert_ne!(attempt.context.plan, other.context.plan);
    let produce_for = |context| {
        produce(
            &projection,
            context,
            EnergyProfile::Generated {
                source: pin.source,
                commitment: pin.commitment,
            },
            &[0],
            &[0],
            &[0; WIDTH],
        )
        .unwrap()
    };
    let [foreign_dealer, _, _] = produce_for(other.context);
    assert!(matches!(
        attempt.slots[0].accept(foreign_dealer),
        Err(Error::Context)
    ));
    let [own_dealer, left, right] = produce_for(attempt.context);
    assert!(matches!(
        attempt.slots[0].accept(own_dealer),
        Err(Error::Consumed)
    ));
    assert!(matches!(
        attempt.slots[1].accept(right),
        Err(Error::Context)
    ));
    assert!(matches!(attempt.slots[2].accept(left), Err(Error::Context)));

    for changed in [
        Position {
            plan: [9; 32],
            ..position
        },
        Position {
            request: [9; 32],
            ..position
        },
        Position {
            session: [9; 32],
            ..position
        },
        Position {
            first_tensor_index: 8,
            ..position
        },
        Position {
            consumer: [9; 32],
            ..position
        },
        Position {
            use_ordinal: 9,
            ..position
        },
    ] {
        // Keep issuance constant for this digest check, so a missing position
        // field cannot be hidden by fresh randomness.
        assert_ne!(
            edge_binding(position, pin.commitment, [1; 32]),
            edge_binding(changed, pin.commitment, [1; 32])
        );
    }
    let mut attempt = admit(position);
    let [mut dealer, _, _] = produce_for(attempt.context);
    let [foreign, _, _] = produce_for(other.context);
    dealer.backing = foreign.backing;
    assert!(matches!(
        attempt.slots[0].accept(dealer),
        Err(Error::Context)
    ));
    drop((attempt, other));
}

#[test]
fn owned_generated_cannot_seal_partial_or_out_of_order_projection() {
    let weights = vec![0; (MAX_LANES + 1) * WIDTH];
    let projection = TiledProjection::new(MAX_LANES + 1, WIDTH, &weights, 1, 1).unwrap();
    let position = position();
    let budgets = budgets();
    let attempt = LocalGeneratedRequest::admit(
        position,
        &projection,
        pin(&projection, position),
        budgets.each_ref(),
    )
    .unwrap()
    .0
    .unwrap();
    let row = || {
        projection
            .row_with_context(attempt.context, LAYOUT, MATERIAL)
            .unwrap()
    };
    let mut dealer = row();
    let tail = Context {
        first_tensor_index: position.first_tensor_index + MAX_LANES as u64,
        ..attempt.context
    };
    let (mut client, _) = issue_reference_with_material(tail, 1, LAYOUT, MATERIAL).unwrap();
    assert!(matches!(
        dealer.prepare_next(&mut client, &[0], &[0]),
        Err(Error::Context)
    ));
    assert!(seal(
        dealer,
        [row(), row()],
        &[0; WIDTH],
        attempt.slots[0].admission.profile
    )
    .is_err());
}

#[test]
fn owned_generated_burns_all_slots_when_produced_backing_cannot_enter_one_slot() {
    let projection = TiledProjection::new(1, WIDTH, &[1; WIDTH], 1, 1).unwrap();
    let position = position();
    let budgets = budgets();
    let mut request = LocalGeneratedRequest::admit(
        position,
        &projection,
        pin(&projection, position),
        budgets.each_ref(),
    )
    .unwrap();
    request.0.as_mut().unwrap().slots[2].expected_backing[0] ^= 1;
    assert!(matches!(
        request.execute(&[0], &[0], &[0; WIDTH]),
        Err(Error::Context)
    ));
    PRODUCER_ENTRIES.with(|count| assert_eq!(count.get(), 1));
    assert!(matches!(
        request.execute(&[0], &[0], &[0; WIDTH]),
        Err(Error::Consumed)
    ));
    assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
}
