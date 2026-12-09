use super::*;
use std::{sync::mpsc, thread, time::Duration};

#[cfg(unix)]
mod process;

const WIDTH: usize = 896;
const POSITION: Position = Position {
    plan: [1; 32],
    request: [2; 32],
    session: [3; 32],
    operation: [4; 32],
    first_tensor_index: 7,
    consumer: [5; 32],
    use_ordinal: 8,
};

fn rows<'p, 'a>(source: &'p TiledProjection<'a>, position: Position) -> [ProjectionRow<'p, 'a>; 3] {
    let row = || {
        source
            .row(
                position.session,
                position.first_tensor_index,
                Layout::Unfused,
                MaterialEncoding::Full,
            )
            .unwrap()
    };
    let [mut dealer, mut left, mut right] = [row(), row(), row()];
    let (context, lanes) = dealer.next_tile().unwrap();
    let (mut client, _) = issue_reference(context, lanes).unwrap();
    // Enter at the preceding masked projection edge. Zero coefficients make
    // the following reference exact and independent of the masked tile word.
    let output = || MaskedOutput {
        binding: client.binding,
        nonce: client.nonce,
        values: Zeroizing::new(vec![client.outputs.as_ref().unwrap()[0]]),
    };
    let outputs = [output(), output()];
    let (_, correction) = dealer.prepare_next(&mut client, &[0], &[0]).unwrap();
    for (row, output) in [&mut left, &mut right].into_iter().zip(outputs) {
        row.evaluate_next(output, &correction).unwrap();
    }
    [dealer, left, right]
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Fault {
    None,
    CancelFinalSquare,
    CorruptFinalReady,
}

fn evaluate_pair<'b>(
    source: &TiledProjection<'_>,
    rows: [ProjectionRow<'_, '_>; 2],
    prepared: &Prepared<'_>,
    budgets: [&'b arithmetic::Budget; 2],
    fault: Fault,
    pin: Option<GeneratedEnergyPin>,
) -> [Result<(Completed<'b>, Ready<'b>), Error>; 2] {
    let (a_send, b_receive) = mpsc::sync_channel(0);
    let (b_send, a_receive) = mpsc::sync_channel(0);
    thread::scope(|scope| {
        let workers = rows
            .into_iter()
            .zip(budgets)
            .zip([(a_send, a_receive), (b_send, b_receive)])
            .enumerate()
            .map(|(role, ((row, budget), (send, receive)))| {
                scope.spawn(move || {
                    let principal = Principal::Evaluator(role as u8);
                    let mut admission = match pin {
                        Some(pin) => {
                            Admission::new_generated(POSITION, source, pin, principal, budget)
                                .unwrap()
                        }
                        None => Admission::new(POSITION, source, principal, budget),
                    };
                    let mut packets = prepared.tiles().iter().flat_map(|tile| {
                        [tile.floor[role].as_bytes(), tile.product[role].as_bytes()]
                    });
                    let mut round = 0;
                    let result = admission.evaluate(
                        row,
                        role as u8,
                        prepared.addend(),
                        |bytes| {
                            let packet = packets.next().ok_or(arithmetic::Error::Context)?;
                            if bytes.len() != packet.len() {
                                return Err(arithmetic::Error::Context);
                            }
                            bytes.copy_from_slice(packet);
                            Ok(())
                        },
                        |outgoing, len| {
                            round += 1;
                            let final_square = 3 * WIDTH.div_ceil(MAX_LANES);
                            let send = || {
                                let mut packet = Zeroizing::new(outgoing.to_vec());
                                if fault == Fault::CorruptFinalReady
                                    && role == 0
                                    && round == final_square + 1
                                {
                                    packet[0] ^= 1;
                                }
                                send.send(packet).map_err(|_| Error::Context)
                            };
                            let receive = || {
                                let incoming: Zeroizing<Vec<u8>> = receive
                                    .recv_timeout(Duration::from_secs(10))
                                    .map_err(|_| Error::Context)?;
                                if incoming.len() != len {
                                    return Err(Error::Context);
                                }
                                Ok(incoming)
                            };
                            if role == 0 {
                                send()?;
                            }
                            let incoming = receive()?;
                            if role == 1 {
                                // Role 1 gets the final square share, then cancels.
                                // Let role 0 finish locally and block on the bound ACK.
                                send()?;
                                if fault == Fault::CancelFinalSquare && round == final_square {
                                    return Err(Error::Context);
                                }
                            }
                            Ok(incoming)
                        },
                    );
                    if fault == Fault::CancelFinalSquare {
                        assert_eq!(
                            round,
                            3 * WIDTH.div_ceil(MAX_LANES) + usize::from(role == 0)
                        );
                    }
                    // Even with access to the original packets, this admission
                    // cannot read bytes again after success or after cancellation.
                    let replay = source
                        .row(
                            POSITION.session,
                            POSITION.first_tensor_index,
                            Layout::Unfused,
                            MaterialEncoding::Full,
                        )
                        .unwrap();
                    assert!(matches!(
                        admission.evaluate(
                            replay,
                            role as u8,
                            prepared.addend(),
                            |_| panic!("replay read material"),
                            |_, _| panic!("replay exchanged")
                        ),
                        Err(Error::Consumed)
                    ));
                    result
                })
            })
            .collect::<Vec<_>>();
        let [left, right] = workers.try_into().ok().unwrap();
        [left.join().unwrap(), right.join().unwrap()]
    })
}

#[test]
fn retained_width_896_floors_and_energy_have_exact_parity_at_test_boundary() {
    let source = TiledProjection::new(1, WIDTH, &[0; WIDTH], 1, 1).unwrap();
    let budgets = [(); 3].map(|_| arithmetic::Budget::new(64 << 20).unwrap());
    let [dealer, left, right] = rows(&source, POSITION);
    let mut admission = Admission::new(POSITION, &source, Principal::Dealer, &budgets[0]);
    // Includes asymmetric floor endpoints and large unsigned ring50 energy.
    let low = -((BOUND << SHIFT) as i64);
    let high = (((BOUND + 1) << SHIFT) - 1) as i64;
    let residual: Vec<_> = (0..WIDTH)
        .map(|index| [low, high, -4097, -1][index % 4])
        .collect();
    let prepared = admission.prepare(dealer, &residual).unwrap();
    let [left, right] = evaluate_pair(
        &source,
        [left, right],
        &prepared,
        [&budgets[1], &budgets[2]],
        Fault::None,
        None,
    );
    let [(left, l), (right, r)] = [left.unwrap(), right.unwrap()];
    let pending = prepared.retire_packets();
    let (dealer, [l, r]) = pending.into_input([Some(l), Some(r)]).unwrap();
    let inputs = [left.into_input(l).unwrap(), right.into_input(r).unwrap()];
    assert!(budgets.iter().all(|budget| budget.used_bytes() > 0));
    let expected_floors: Vec<_> = residual.iter().map(|x| x.div_euclid(1 << SHIFT)).collect();
    let expected_energy = GUARD + expected_floors.iter().map(|x| (x * x) as u64).sum::<u64>();
    assert!(expected_energy <= energy_limit(WIDTH, GUARD).unwrap());
    for input in &inputs {
        assert_eq!(
            input.word.wrapping_sub(*dealer.mask) & (RING - 1),
            expected_energy
        );
        let actual: Vec<_> = input
            .floors
            .tiles
            .iter()
            .zip(&dealer.floors.tiles)
            .flat_map(|(masked, masks)| {
                masked
                    .values()
                    .iter()
                    .zip(masks.values())
                    .map(|(&word, &r)| signed(word.wrapping_sub(r) & (RING - 1), OUTPUT_BITS))
            })
            .collect();
        assert_eq!(actual, expected_floors);
    }
    drop((dealer, inputs));
    assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
}

fn generated_pin(source: [u8; 32], projection: &TiledProjection<'_>) -> GeneratedEnergyPin {
    GeneratedEnergyPin {
        source,
        norm_site: POSITION.operation,
        guard: GENERATED_ENERGY_GUARD,
        commitment: GeneratedEnergyPin::commitment(source, POSITION.operation, projection).unwrap(),
    }
}

#[test]
fn generated_guard_has_exact_zero_near_epsilon_and_mixed_energy_in_both_roles() {
    let source = TiledProjection::new(1, WIDTH, &[0; WIDTH], 1, 1).unwrap();
    let pin = generated_pin([9; 32], &source);
    let budgets = [(); 3].map(|_| arithmetic::Budget::new(64 << 20).unwrap());
    let mut near_epsilon = [0; WIDTH];
    near_epsilon[0] = 123 << SHIFT;
    let mut mixed = [0; WIDTH];
    mixed[0] = -4097; // Floors to -2.
    mixed[WIDTH / 2] = 3 << SHIFT;
    mixed[WIDTH - 1] = -((BOUND << SHIFT) as i64);
    // Independently round the exact decimal conversion and add signed squares.
    let guard = ((896u64 << 24) + 500_000) / 1_000_000;
    assert_eq!(guard, 15_032);
    for (residual, energy) in [
        ([0; WIDTH], guard),
        (near_epsilon, guard + 123 * 123),
        (mixed, guard + 4 + 9 + (1 << 38)),
    ] {
        let [dealer, left, right] = rows(&source, POSITION);
        let mut admission =
            Admission::new_generated(POSITION, &source, pin, Principal::Dealer, &budgets[0])
                .unwrap();
        let prepared = admission.prepare(dealer, &residual).unwrap();
        let [left, right] = evaluate_pair(
            &source,
            [left, right],
            &prepared,
            [&budgets[1], &budgets[2]],
            Fault::None,
            Some(pin),
        );
        let (left, l) = left.unwrap();
        let (right, r) = right.unwrap();
        let (dealer, [l, r]) = prepared
            .retire_packets()
            .into_input([Some(l), Some(r)])
            .unwrap();
        for input in [left.into_input(l).unwrap(), right.into_input(r).unwrap()] {
            assert_eq!(input.word.wrapping_sub(*dealer.mask) & (RING - 1), energy);
        }
        drop(dealer);
        assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
    }
}

#[test]
fn generated_guard_refuses_wrong_pin_width_and_range_before_material() {
    let source = TiledProjection::new(1, WIDTH, &[0; WIDTH], 1, 1).unwrap();
    let other_projection = TiledProjection::new(1, WIDTH, &[1; WIDTH], 1, 1).unwrap();
    let wrong_width = TiledProjection::new(1, 1, &[0], 1, 1).unwrap();
    let pin = generated_pin([9; 32], &source);
    let budget = arithmetic::Budget::new(64 << 20).unwrap();
    for principal in [
        Principal::Dealer,
        Principal::Evaluator(0),
        Principal::Evaluator(1),
    ] {
        for (source, pin, expected) in [
            (
                &source,
                GeneratedEnergyPin {
                    guard: GUARD,
                    ..pin
                },
                Error::Context,
            ),
            (
                &source,
                GeneratedEnergyPin {
                    guard: u64::MAX,
                    ..pin
                },
                Error::Context,
            ),
            (
                &source,
                GeneratedEnergyPin {
                    source: [8; 32],
                    ..pin
                },
                Error::Context,
            ),
            (
                &source,
                GeneratedEnergyPin {
                    norm_site: [8; 32],
                    ..pin
                },
                Error::Context,
            ),
            (&other_projection, pin, Error::Context),
            (&wrong_width, pin, Error::Domain),
        ] {
            assert!(matches!(
                Admission::new_generated(POSITION, source, pin, principal, &budget),
                Err(error) if error == expected
            ));
        }
    }

    let [dealer, _, _] = rows(&source, POSITION);
    let mut admission =
        Admission::new_generated(POSITION, &source, pin, Principal::Dealer, &budget).unwrap();
    let mut residual = [0; WIDTH];
    residual[WIDTH - 1] = ((BOUND + 1) << SHIFT) as i64;
    let position = admission.claim(&dealer, Principal::Dealer).unwrap();
    assert!(matches!(
        admission.prepare_claimed(position, dealer, &residual, |_| panic!(
            "range reached producer"
        )),
        Err(Error::Domain)
    ));
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn retained_addend_rejects_profile_substitution_before_tile_reads() {
    let source = TiledProjection::new(1, WIDTH, &[0; WIDTH], 1, 1).unwrap();
    let pin = generated_pin([9; 32], &source);
    let other = generated_pin([8; 32], &source);
    let budget = arithmetic::Budget::new(64 << 20).unwrap();
    for issued in [None, Some(pin)] {
        let [dealer, left, right] = rows(&source, POSITION);
        let mut admission = match issued {
            Some(pin) => {
                Admission::new_generated(POSITION, &source, pin, Principal::Dealer, &budget)
                    .unwrap()
            }
            None => Admission::new(POSITION, &source, Principal::Dealer, &budget),
        };
        let prepared = admission.prepare(dealer, &[0; WIDTH]).unwrap();
        let baseline = budget.used_bytes();
        for (role, row) in [(0, left), (1, right)] {
            let principal = Principal::Evaluator(role);
            let mut evaluator = match (issued, role) {
                (Some(_), 0) => Admission::new(POSITION, &source, principal, &budget),
                _ => {
                    Admission::new_generated(POSITION, &source, other, principal, &budget).unwrap()
                }
            };
            assert!(matches!(
                evaluator.evaluate(
                    row,
                    role,
                    prepared.addend(),
                    |_| panic!("read wrong profile"),
                    |_, _| unreachable!()
                ),
                Err(Error::Context)
            ));
            assert_eq!(budget.used_bytes(), baseline);
        }
        drop(prepared);
        assert_eq!(budget.used_bytes(), 0);
    }
}

#[test]
fn retained_admission_burns_wrong_role_row_and_resource_failures_before_read() {
    let source = TiledProjection::new(1, WIDTH, &[0; WIDTH], 1, 1).unwrap();
    let budget = arithmetic::Budget::new(64 << 20).unwrap();
    let row = |first| {
        source
            .row(
                POSITION.session,
                first,
                Layout::Unfused,
                MaterialEncoding::Full,
            )
            .unwrap()
    };
    for (role, first) in [
        (1, POSITION.first_tensor_index),
        (0, POSITION.first_tensor_index + 1),
    ] {
        let mut admission = Admission::new(POSITION, &source, Principal::Evaluator(0), &budget);
        for (role, first, expected) in [
            (role, first, Error::Context),
            (0, POSITION.first_tensor_index, Error::Consumed),
        ] {
            assert!(matches!(
                admission.evaluate(row(first), role, &[], |_| panic!("read before claim"), |_, _| unreachable!()),
                Err(error) if error == expected
            ));
            assert_eq!(budget.used_bytes(), 0);
        }
    }
    let tiny = arithmetic::Budget::new(1).unwrap();
    let mut dealer = Admission::new(POSITION, &source, Principal::Dealer, &tiny);
    let mut evaluator = Admission::new(POSITION, &source, Principal::Evaluator(0), &tiny);
    assert!(matches!(
        dealer.prepare(row(POSITION.first_tensor_index), &[0; WIDTH]),
        Err(Error::Resource)
    ));
    assert!(matches!(
        evaluator.evaluate(
            row(POSITION.first_tensor_index),
            0,
            &[],
            |_| panic!("read before reserve"),
            |_, _| unreachable!()
        ),
        Err(Error::Resource)
    ));
    assert_eq!(tiny.used_bytes(), 0);
}

#[test]
fn managed_admission_burns_malformed_addend_across_readers() {
    let source = TiledProjection::new(1, WIDTH, &[0; WIDTH], 1, 1).unwrap();
    let budget = arithmetic::Budget::new(64 << 20).unwrap();
    let [_, row, retry] = rows(&source, POSITION);
    let mut admission =
        Admission::new_channel(POSITION, &source, Principal::Evaluator(0), [6; 32], &budget);
    let mut reads = 0;
    assert!(matches!(
        admission.evaluate_channel(
            row,
            0,
            |bytes| {
                assert_eq!(bytes.len(), frame_bytes(WIDTH).unwrap());
                reads += 1;
                Ok(())
            },
            |_, _| panic!("malformed addend reached peer")
        ),
        Err(Error::Context)
    ));
    assert_eq!(reads, 1);
    assert!(matches!(
        admission.evaluate_channel(
            retry,
            0,
            |_| panic!("replacement reader restarted admission"),
            |_, _| unreachable!()
        ),
        Err(Error::Consumed)
    ));
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn retained_late_cancellation_blocks_dealer_release_and_retires_all_budgets() {
    let source = TiledProjection::new(1, WIDTH, &[0; WIDTH], 1, 1).unwrap();
    let budgets = [(); 3].map(|_| arithmetic::Budget::new(64 << 20).unwrap());
    let [dealer, left, right] = rows(&source, POSITION);
    let mut admission = Admission::new(POSITION, &source, Principal::Dealer, &budgets[0]);
    let prepared = admission.prepare(dealer, &[0; WIDTH]).unwrap();
    let result = evaluate_pair(
        &source,
        [left, right],
        &prepared,
        [&budgets[1], &budgets[2]],
        Fault::CancelFinalSquare,
        None,
    );
    assert!(result
        .into_iter()
        .all(|role| matches!(role, Err(Error::Context))));
    assert!(budgets[0].used_bytes() > 0);
    drop(prepared);
    assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
}

#[test]
fn retained_one_sided_ready_cannot_authorize_either_successor() {
    let source = TiledProjection::new(1, WIDTH, &[0; WIDTH], 1, 1).unwrap();
    let budgets = [(); 3].map(|_| arithmetic::Budget::new(64 << 20).unwrap());
    let [dealer, left, right] = rows(&source, POSITION);
    let mut admission = Admission::new(POSITION, &source, Principal::Dealer, &budgets[0]);
    let prepared = admission.prepare(dealer, &[0; WIDTH]).unwrap();
    let [left, right] = evaluate_pair(
        &source,
        [left, right],
        &prepared,
        [&budgets[1], &budgets[2]],
        Fault::CorruptFinalReady,
        None,
    );
    // Role 0 sees a valid peer acknowledgement; role 1 sees a corrupted one.
    // A local Completed and Ready are insufficient to authorize role 0.
    let (completed, ready) = left.unwrap();
    assert!(matches!(right, Err(Error::Context)));
    assert!(matches!(
        prepared.retire_packets().into_input([Some(ready), None]),
        Err(Error::Context)
    ));
    assert_eq!(budgets[0].used_bytes(), 0);
    assert_eq!(budgets[2].used_bytes(), 0);
    assert!(budgets[1].used_bytes() > 0);
    drop(completed);
    assert_eq!(budgets[1].used_bytes(), 0);
}
