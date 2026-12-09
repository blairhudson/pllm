use super::super::tests::{budgets, pin, position};
use super::*;
use std::time::Duration;

fn next() -> IntervalPosition {
    IntervalPosition {
        issuance: [21; 32],
        exponent_wire: [22; 32],
        multiplier_wire: [23; 32],
    }
}

fn deadline() -> Instant {
    Instant::now() + Duration::from_secs(30)
}

#[test]
fn generated_managed_interval_exact_projection_floor_energy_and_successor() {
    const Q24: i64 = 1 << 24;
    const Q12: i64 = 1 << 12;
    let sign = |i| if i % 2 == 0 { 1i64 } else { -1 };
    let weights: [u64; WIDTH] = std::array::from_fn(|i| (sign(i) * Q12) as u64 & mask(N));
    // Independent Decimal LUT in projected_oracle gives SiLU(1) = 2995
    // codes. Up is unity; signed dot products are ±2995 * Q12 in Q24.
    let projected = |i| sign(i) * 2995 * Q12;
    let addend = |i: usize| [-4097, -1, 4095, 4096][i % 4];
    let residual: [i64; WIDTH] = std::array::from_fn(|i| addend(i) - projected(i));
    let expected_floors = residual
        .iter()
        .enumerate()
        .map(|(i, value)| (projected(i) + value).div_euclid(Q12))
        .collect::<Vec<_>>();
    let energy = 15_032 + expected_floors.iter().map(|x| x.pow(2) as u64).sum::<u64>();
    assert_eq!(energy, 16_376);
    let expected = [u64::from(energy.ilog2()), 1 << (49 - energy.ilog2())];
    assert_eq!(expected, [13, 1 << 36]); // Guard=1 would select exponent 10.

    let source = TiledProjection::new(1, WIDTH, &weights, 1, 1).unwrap();
    let budgets = budgets();
    let mut request = LocalGeneratedRequest::admit(
        position(),
        &source,
        pin(&source, position()),
        budgets.each_ref(),
    )
    .unwrap();
    let accepted = request
        .run_interval(&[Q24], &[Q24], &residual, next(), deadline(), Fault::None)
        .unwrap();
    let dealer = accepted.dealer.local_row_oracle();
    let masks = accepted.dealer.oracle_masks();
    let values = accepted.roles.each_ref().map(|role| {
        let (masked, input) = role.pending.local_oracle();
        let floors = input
            .floors
            .tiles
            .iter()
            .zip(&dealer.floors.tiles)
            .flat_map(|(values, masks)| values.values().iter().zip(masks.values()))
            .map(|(&value, &mask)| signed(value.wrapping_sub(mask) & (RING - 1), OUTPUT_BITS))
            .collect::<Vec<_>>();
        assert_eq!(floors, expected_floors);
        assert_eq!(*input.word, 0); // Original energy word moved into native Interval50.
        masked
    });
    assert_eq!(values[0], values[1]);
    let decoded = std::array::from_fn(|i| values[0][i].wrapping_sub(masks[i]) & mask([13, 50][i]));
    assert_eq!(decoded, expected);
    assert!(budgets.iter().all(|budget| budget.used_bytes() > 0));
    assert!(matches!(
        request.execute_interval(&[], &[], &[], next(), deadline()),
        Err(Error::Consumed)
    ));
    accepted.retire();
    assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
}

#[test]
fn generated_managed_interval_refuses_substitution_and_lost_last_receipt() {
    let source = TiledProjection::new(1, WIDTH, &[0; WIDTH], 1, 1).unwrap();
    let loss = Arc::new(AtomicU8::new(0));
    for fault in [
        Fault::SubstituteOwner,
        Fault::SubstituteSuccessor,
        Fault::LoseLastReceipt(loss.clone()),
    ] {
        let budgets = budgets();
        let mut request = LocalGeneratedRequest::admit(
            position(),
            &source,
            pin(&source, position()),
            budgets.each_ref(),
        )
        .unwrap();
        assert!(matches!(
            request.run_interval(&[0], &[0], &[0; WIDTH], next(), deadline(), fault),
            Err(Error::Context)
        ));
        assert!(matches!(
            request.execute(&[], &[], &[]),
            Err(Error::Consumed)
        ));
        assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
    }
    // The first receipt reached the dealer and the fault dropped the last.
    assert_eq!(loss.load(Ordering::Relaxed), 3);
}

#[test]
fn generated_managed_interval_public_entry_retires_and_replays_no_io() {
    let source = TiledProjection::new(1, WIDTH, &[0; WIDTH], 1, 1).unwrap();
    let budgets = budgets();
    let admit = || {
        LocalGeneratedRequest::admit(
            position(),
            &source,
            pin(&source, position()),
            budgets.each_ref(),
        )
        .unwrap()
    };
    let mut expired = admit();
    assert!(matches!(
        expired.execute_interval(&[0], &[0], &[0; WIDTH], next(), Instant::now()),
        Err(Error::Context)
    ));
    assert!(matches!(
        expired.execute_interval(&[], &[], &[], next(), deadline()),
        Err(Error::Consumed)
    ));
    assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
    let mut request = admit();
    request
        .execute_interval(&[0], &[0], &[0; WIDTH], next(), deadline())
        .unwrap();
    assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
}
