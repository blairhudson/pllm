use super::*;
use crate::shared_allocation::{OwnedBudget, OwnedBudgetContext};
use pllm_core::edge_contract::{EdgeIdentity, Shape};

type C = OwnedBudgetContext;
const OP: [u8; 32] = [10; 32];
const W: [i64; 6] = [3073, -1025, -4097, 7, 15, 4095];
const SKIP: [i64; 3] = [-1, 2, -3];
const LAYOUT: MatrixLayout = MatrixLayout::OutputInput;

fn dealer(budget: &OwnedBudget, source: u8) -> OwnedLocalDealer {
    OwnedLocalDealer::new(
        SourceIdentity::new([source; 32], [2; 32], approved_implementation()),
        [3; 32],
        [4; 32],
        budget,
    )
    .unwrap()
}

fn edge(
    dealer: &OwnedLocalDealer,
    producer: u8,
    wire: u8,
    shape: &[usize],
    first: u64,
    scale: u8,
) -> EdgeDescriptor {
    EdgeDescriptor::new(
        EdgeIdentity::new(
            dealer.source,
            dealer.plan,
            [producer; 32],
            [wire; 32],
            first,
        ),
        Shape::new(shape).unwrap(),
        Numeric::new(BITS, scale, Interpretation::Signed).unwrap(),
        Representation::CommonAdditiveMasked,
        None,
    )
    .unwrap()
}

fn words() -> [u64; 6] {
    W.map(|v| (v as u64) & mask(BITS))
}

fn pin(dealer: &OwnedLocalDealer) -> GeneratedProjectionResidualPin {
    GeneratedProjectionResidualPin {
        session: dealer.session,
        context: edge(dealer, 8, 15, &[2], 4, 12),
        skip: edge(dealer, 6, 16, &[3], 6, 12),
        output: edge(dealer, 10, 17, &[3], 6, 24),
        projection_operation: [9; 32],
        operands: [[6; 32], [9; 32]],
        recipient: [11; 32],
        coefficients: generated_o_digest(2, 3, LAYOUT, &words()).unwrap(),
    }
}

fn root(
    dealer: &mut OwnedLocalDealer,
    edge: EdgeDescriptor,
    row: &[i64],
) -> (DealerMaskFor<C, Ring>, [CommonMaskedFor<C, Ring>; 2]) {
    dealer
        .prepare_root(edge, BoundRange::new(-20, 20).unwrap(), OP)
        .unwrap()
        .encode(row)
        .unwrap()
}

fn verify(
    mask: DealerMaskFor<C, Ring>,
    roles: [ProjectionResidualRole<'_, C>; 2],
    context: [i64; 2],
) {
    // Open only the terminal test result. Integer oracle works on the original
    // signed inputs and has no dependency on the ring kernel or interval code.
    let expected =
        [0, 1, 2].map(|j| W[2 * j] * context[0] + W[2 * j + 1] * context[1] + 4096 * SKIP[j]);
    assert!(expected.iter().any(|value| value % 4096 != 0));
    for role in roles {
        let output = role.finish().unwrap();
        assert_eq!(output.binding, mask.binding);
        for ((&word, &r), value) in output
            .backing
            .values()
            .iter()
            .zip(mask.backing.values())
            .zip(expected)
        {
            assert_eq!(
                word.wrapping_sub(r) & ((1 << 50) - 1),
                (value as u64) & ((1 << 50) - 1)
            );
        }
    }
}

#[test]
fn attention_values_to_o_and_skip_matches_signed_q24_without_intermediate_open() {
    let budget = OwnedBudget::new(crate::shared_allocation::MAX_ALLOCATION_BYTES).unwrap();
    let mut dealer = dealer(&budget, 1);
    let pin = pin(&dealer);
    let q12_edge = |wire| edge(&dealer, 5, wire, &[2], 0, 12);
    let softmax =
        CausalSoftmaxSpec::checked(q12_edge(20), q12_edge(21), &[0, 1], [7; 32], [8; 32]).unwrap();
    let scores = budget
        .charge_external(2 * size_of::<i64>())
        .unwrap()
        .try_build(|budget| {
            let mut payload = allocate(2, budget)?;
            payload.extend_from_slice(&[0i64, 1]);
            Ok(Zeroizing::new(payload))
        })
        .unwrap();
    let mut working = budget
        .charge_external(causal_softmax_bootstrap_bytes().unwrap())
        .unwrap();
    let quote = causal_softmax_resources(&dealer, &softmax, &scores, &working).unwrap();
    working.resize_payload(quote.total_reserved_bytes).unwrap();
    let (p_mask, p_control, [mut p0, mut p1]) = causal_softmax_from_reserved(
        &mut dealer,
        softmax,
        scores,
        working,
        CausalSoftmaxWorkLimit(quote.work.total),
    )
    .unwrap();
    let mut p0_step = p0.begin(&mut || false).unwrap();
    let mut p1_step = p1.begin(&mut || false).unwrap();
    loop {
        match (p0_step, p1_step) {
            (CausalSoftmaxStepFor::Frame(a), CausalSoftmaxStepFor::Frame(b)) => {
                p0_step = p0.advance(b.bytes().unwrap(), &mut || false).unwrap();
                p1_step = p1.advance(a.bytes().unwrap(), &mut || false).unwrap();
            }
            (CausalSoftmaxStepFor::Ready, CausalSoftmaxStepFor::Ready) => break,
            _ => panic!("unpaired softmax steps"),
        }
    }
    let value = edge(&dealer, 6, 22, &[2, 2], 0, 12);
    let (v_mask, [v0, v1]) = dealer
        .prepare_root(value, BoundRange::new(-20, 20).unwrap(), [8; 32])
        .unwrap()
        .encode(&[-1, 1, 1, -1])
        .unwrap();
    let (context_mask, [mut context0, mut context1]) =
        generated_attention_values(&mut dealer, p_mask, p_control, v_mask, pin.context, OP)
            .unwrap();
    let mut a = context0
        .begin(p0.finish().unwrap(), v0, &mut || false)
        .unwrap();
    let mut b = context1
        .begin(p1.finish().unwrap(), v1, &mut || false)
        .unwrap();
    loop {
        match (
            context0.advance(b.bytes().unwrap(), &mut || false).unwrap(),
            context1.advance(a.bytes().unwrap(), &mut || false).unwrap(),
        ) {
            (Some(next_a), Some(next_b)) => (a, b) = (next_a, next_b),
            (None, None) => break,
            _ => panic!("unpaired AttentionValues steps"),
        }
    }
    let (skip_mask, [skip0, skip1]) = root(&mut dealer, pin.skip, &SKIP);
    let coefficients = words();
    let (mask, mut roles) = generated_projection_residual(
        &mut dealer,
        pin,
        LAYOUT,
        &coefficients,
        context_mask.finish().unwrap(),
        skip_mask,
    )
    .unwrap();
    roles[0]
        .evaluate(context0.finish().unwrap(), skip0, &mut || false)
        .unwrap();
    roles[1]
        .evaluate(context1.finish().unwrap(), skip1, &mut || false)
        .unwrap();
    // For scores [0,1], the independent probability codes are [2063,2064].
    verify(mask.finish().unwrap(), roles, [0, -1]);
}

#[test]
fn rejects_layout_coefficient_order_semantic_order_row_and_foreign_source() {
    let budget = OwnedBudget::new(1 << 20).unwrap();
    let mut local = dealer(&budget, 1);
    let mut foreign = dealer(&budget, 2);
    let good = pin(&local);
    let foreign_pin = pin(&foreign);
    let coefficients = words();
    for fault in 0..6 {
        let (context, _) = if fault == 5 {
            root(&mut foreign, foreign_pin.context, &[1, -1])
        } else {
            root(&mut local, good.context, &[1, -1])
        };
        let (skip, _) = root(&mut local, good.skip, &SKIP);
        let mut spec = good;
        let mut w = coefficients;
        let mut layout = LAYOUT;
        match fault {
            0 => layout = MatrixLayout::InputOutput,
            1 => w.swap(1, 2),
            2 => spec.operands.swap(0, 1),
            3 => spec.output = edge(&local, 10, 17, &[3], 7, 24),
            4 => spec.session = [99; 32],
            5 => (),
            _ => unreachable!(),
        }
        let issuance = local.counter;
        assert!(
            generated_projection_residual(&mut local, spec, layout, &w, context, skip).is_err()
        );
        assert_eq!(local.counter, issuance);
    }
}

#[test]
fn missing_receipt_wrong_role_or_cancel_wipes_both_slots_and_dealer_mask() {
    let budget = OwnedBudget::new(1 << 20).unwrap();
    let mut local = dealer(&budget, 1);
    let pin = pin(&local);
    let coefficients = words();
    for fault in 0..4 {
        let (context, [x0, x1]) = root(&mut local, pin.context, &[1, -1]);
        let (skip, [s0, s1]) = root(&mut local, pin.skip, &SKIP);
        let (mask, [mut left, mut right]) =
            generated_projection_residual(&mut local, pin, LAYOUT, &coefficients, context, skip)
                .unwrap();
        let registry = Arc::clone(&left.shared);
        if fault == 2 {
            // Same exact owners, but wired to the other evaluator.
            assert!(matches!(
                right.evaluate(x0, s0, &mut || false),
                Err(Error::Context)
            ));
        } else {
            left.evaluate(x0, s0, &mut || false).unwrap();
            match fault {
                0 => assert!(matches!(right.finish(), Err(Error::Consumed))),
                1 => assert!(matches!(
                    right.evaluate(x1, s1, &mut || true),
                    Err(Error::Consumed)
                )),
                3 => {
                    let (_, [_, different_mask]) = root(&mut local, pin.context, &[1, -1]);
                    assert!(matches!(
                        right.evaluate(different_mask, s1, &mut || false),
                        Err(Error::Context)
                    ));
                }
                _ => unreachable!(),
            }
        }
        assert!(matches!(left.finish(), Err(Error::Consumed)));
        assert!(matches!(mask.finish(), Err(Error::Consumed)));
        for slot in &registry.slots {
            let state = slot.state.lock().unwrap();
            assert!(state.pending.is_none());
            assert!(state.dealer_mask.is_none());
        }
    }
}

#[test]
fn summed_interval_refuses_quarter_ring_crossing_before_issuance() {
    let budget = OwnedBudget::new(1 << 20).unwrap();
    let mut local = dealer(&budget, 1);
    let mut pin = pin(&local);
    let coefficients = [1u64 << 47, 0, 1, 0, 1, 0];
    pin.coefficients = generated_o_digest(2, 3, LAYOUT, &coefficients).unwrap();
    let (context, _) = local
        .prepare_root(pin.context, BoundRange::new(1, 2).unwrap(), OP)
        .unwrap()
        .encode(&[1, 1])
        .unwrap();
    let (skip, _) = local
        .prepare_root(
            pin.skip,
            BoundRange::new(1 << 35, (1 << 35) + 1).unwrap(),
            OP,
        )
        .unwrap()
        .encode(&[1 << 35; 3])
        .unwrap();
    let issuance = local.counter;
    assert!(matches!(
        generated_projection_residual(&mut local, pin, LAYOUT, &coefficients, context, skip),
        Err(Error::Domain)
    ));
    assert_eq!(local.counter, issuance);
}

fn tiled_pin(
    local: &OwnedLocalDealer,
    coefficients: &[u64],
) -> GeneratedTiledProjectionResidualPin {
    let span = |tile| [256, 256, 256, 128][tile];
    let first = |tile| 37 + 256 * tile as u64;
    GeneratedTiledProjectionResidualPin {
        session: local.session,
        context: edge(local, 8, 15, &[1], 4, 12),
        skip_tiles: std::array::from_fn(|tile| {
            edge(local, 6, 20 + tile as u8, &[span(tile)], first(tile), 12)
        }),
        output_tiles: std::array::from_fn(|tile| {
            edge(local, 10, 30 + tile as u8, &[span(tile)], first(tile), 24)
        }),
        projection_operation: [9; 32],
        operands: [[6; 32], [9; 32]],
        recipient: [11; 32],
        coefficients: generated_tiled_o_digest(LAYOUT, coefficients).unwrap(),
    }
}

fn tiled_skip(
    local: &mut OwnedLocalDealer,
    pin: GeneratedTiledProjectionResidualPin,
    rows: &[i64; 896],
) -> (Masks<C, 4>, [Values<C, 4>; 2]) {
    let [a, b, c, d] = std::array::from_fn(|i| {
        let lanes = pin.skip_tiles[i].shape().elements();
        root(local, pin.skip_tiles[i], &rows[256 * i..256 * i + lanes])
    });
    let (a, [a0, a1]) = a;
    let (b, [b0, b1]) = b;
    let (c, [c0, c1]) = c;
    let (d, [d0, d1]) = d;
    ([a, b, c, d], [[a0, b0, c0, d0], [a1, b1, c1, d1]])
}

#[test]
fn tiled_o_skip_matches_signed_q24_oracle_across_all_896_lanes() {
    let budget = OwnedBudget::new(1 << 20).unwrap();
    let mut local = dealer(&budget, 1);
    let weights: [i64; 896] = std::array::from_fn(|lane| lane as i64 * 17 - 7139);
    let skip = std::array::from_fn(|lane| (lane % 39) as i64 - 19);
    let weights_ring = weights.map(|value| value as u64 & mask(50));
    let pin = tiled_pin(&local, &weights_ring);
    let (x_mask, [x0, x1]) = root(&mut local, pin.context, &[-7]);
    let (skip_mask, [s0, s1]) = tiled_skip(&mut local, pin, &skip);
    let (pending, [mut left, mut right]) = generated_tiled_projection_residual(
        &mut local,
        pin,
        LAYOUT,
        &weights_ring,
        x_mask,
        skip_mask,
    )
    .unwrap();
    left.evaluate_tiles(x0, s0, &mut || false).unwrap();
    right.evaluate_tiles(x1, s1, &mut || false).unwrap();
    let (masks, pair) = pending.finish_pair([left, right]).unwrap();
    for (role, values) in pair.into_iter().enumerate() {
        let mut lane = 0;
        for (tile, (values, masks)) in values.into_iter().zip(&masks).enumerate() {
            assert_eq!(usize::from(values.role), role);
            assert_eq!(masks.binding, values.binding);
            assert_eq!(values.binding.descriptor, pin.output_tiles[tile]);
            assert_eq!(values.backing.values().len(), [256, 256, 256, 128][tile]);
            for (&common, &r) in values.backing.values().iter().zip(masks.backing.values()) {
                let expected = -7 * i128::from(weights[lane]) + 4096 * i128::from(skip[lane]);
                assert_eq!(
                    i128::from(signed(common.wrapping_sub(r) & mask(50), 50)),
                    expected,
                    "role {role}, lane {lane}",
                );
                lane += 1;
            }
        }
        assert_eq!(lane, 896);
    }
}

#[test]
fn tiled_o_skip_refuses_bad_coverage_coefficients_and_tail_range_before_issuance() {
    let budget = OwnedBudget::new(1 << 20).unwrap();
    let mut local = dealer(&budget, 1);
    let mut foreign = dealer(&budget, 2);
    for fault in 0..8 {
        let mut coefficients = [1; 896];
        let mut pin = tiled_pin(&local, &coefficients);
        let mut layout = LAYOUT;
        let (x_mask, _) = local
            .prepare_root(pin.context, BoundRange::new(1, 2).unwrap(), OP)
            .unwrap()
            .encode(&[1])
            .unwrap();
        let mut skip = pin.skip_tiles.map(|edge| {
            let lanes = edge.shape().elements();
            local
                .prepare_root(edge, BoundRange::new(0, 1).unwrap(), OP)
                .unwrap()
                .encode(&[0; 256][..lanes])
                .unwrap()
                .0
        });
        match fault {
            0 => skip.swap(0, 1),
            1 => pin.output_tiles[2] = pin.output_tiles[1],
            2 => pin.output_tiles[3] = edge(&local, 10, 33, &[128], 806, 24),
            3 => coefficients[895] = 2,
            4 => layout = MatrixLayout::InputOutput,
            5 => {
                coefficients[895] = ((1 << 19) + 1) * 4096;
                pin.coefficients = generated_tiled_o_digest(LAYOUT, &coefficients).unwrap();
            }
            6 => {
                coefficients[895] = ((-(1i64 << 31) - 1) as u64) & mask(50);
                pin.coefficients = generated_tiled_o_digest(LAYOUT, &coefficients).unwrap();
            }
            7 => {
                let outside = edge(&foreign, 6, 23, &[128], 805, 12);
                skip[3] = root(&mut foreign, outside, &[0; 128]).0;
            }
            _ => unreachable!(),
        }
        let issuance = local.counter;
        let result = generated_tiled_projection_residual(
            &mut local,
            pin,
            layout,
            &coefficients,
            x_mask,
            skip,
        );
        assert!(result.is_err(), "fault {fault}");
        assert_eq!(local.counter, issuance);
    }
}

#[test]
fn tiled_o_skip_pair_failure_retires_all_spans_and_dealer_mask() {
    let budget = OwnedBudget::new(1 << 20).unwrap();
    let mut local = dealer(&budget, 1);
    let coefficients = [1; 896];
    let pin = tiled_pin(&local, &coefficients);
    for fault in 0..8 {
        let (x_mask, [x0, x1]) = root(&mut local, pin.context, &[1]);
        let (skip_mask, [s0, mut s1]) = tiled_skip(&mut local, pin, &[0; 896]);
        let (pending, [mut left, mut right]) = generated_tiled_projection_residual(
            &mut local,
            pin,
            LAYOUT,
            &coefficients,
            x_mask,
            skip_mask,
        )
        .unwrap();
        let registry = Arc::clone(&left.shared);
        if fault == 2 {
            assert!(matches!(
                right.evaluate_tiles(x0, s0, &mut || false),
                Err(Error::Context)
            ));
        } else if fault == 1 {
            right.evaluate_tiles(x1, s1, &mut || false).unwrap();
        } else {
            left.evaluate_tiles(x0, s0, &mut || false).unwrap();
            match fault {
                0 => (),
                3 => {
                    s1.swap(0, 1);
                    assert!(matches!(
                        right.evaluate_tiles(x1, s1, &mut || false),
                        Err(Error::Context)
                    ));
                }
                4 => {
                    let (_, [_, replacement]) = root(&mut local, pin.skip_tiles[3], &[0; 128]);
                    s1[3] = replacement;
                    assert!(matches!(
                        right.evaluate_tiles(x1, s1, &mut || false),
                        Err(Error::Context)
                    ));
                }
                5 => {
                    let mut first = true;
                    let stop = &mut || !std::mem::replace(&mut first, false);
                    assert!(matches!(
                        right.evaluate_tiles(x1, s1, stop),
                        Err(Error::Consumed)
                    ));
                }
                6 => right.evaluate_tiles(x1, s1, &mut || false).unwrap(),
                7 => {
                    right.evaluate_tiles(x1, s1, &mut || false).unwrap();
                    let (_, [fresh_context, _]) = root(&mut local, pin.context, &[1]);
                    let (_, [fresh_skip, _]) = tiled_skip(&mut local, pin, &[0; 896]);
                    assert!(matches!(
                        left.evaluate_tiles(fresh_context, fresh_skip, &mut || false),
                        Err(Error::Context)
                    ));
                }
                _ => unreachable!(),
            }
        }
        let roles = if fault == 6 {
            [right, left]
        } else {
            [left, right]
        };
        assert!(pending.finish_pair(roles).is_err(), "fault {fault}");
        for slot in &registry.slots {
            let state = slot.state.lock().unwrap();
            assert!(state.pending.is_none());
            assert!(state.output_lease.is_none());
            assert!(state.dealer_mask.is_none());
        }
    }
}

#[test]
fn tiled_o_skip_short_owner_refuses_at_dealer_and_evaluator() {
    let budget = OwnedBudget::new(1 << 20).unwrap();
    let mut local = dealer(&budget, 1);
    let coefficients = [1; 896];
    let pin = tiled_pin(&local, &coefficients);
    let (mut context, _) = root(&mut local, pin.context, &[1]);
    let (skip, _) = tiled_skip(&mut local, pin, &[0; 896]);
    let MaskBackingFor::Fresh(words) = &mut context.backing else {
        unreachable!();
    };
    words.pop();
    let issuance = local.counter;
    assert!(matches!(
        generated_tiled_projection_residual(&mut local, pin, LAYOUT, &coefficients, context, skip),
        Err(Error::Context)
    ));
    assert_eq!(local.counter, issuance);

    let (context, [x0, x1]) = root(&mut local, pin.context, &[1]);
    let (skip, [s0, mut s1]) = tiled_skip(&mut local, pin, &[0; 896]);
    let (pending, [mut left, mut right]) =
        generated_tiled_projection_residual(&mut local, pin, LAYOUT, &coefficients, context, skip)
            .unwrap();
    let registry = Arc::clone(&left.shared);
    left.evaluate_tiles(x0, s0, &mut || false).unwrap();
    let CommonBackingFor::Root(words) = &mut s1[3].backing else {
        unreachable!();
    };
    words.pop();
    assert!(matches!(
        right.evaluate_tiles(x1, s1, &mut || false),
        Err(Error::Context)
    ));
    assert!(pending.finish_pair([left, right]).is_err());
    for slot in &registry.slots {
        let state = slot.state.lock().unwrap();
        assert!(state.pending.is_none());
        assert!(state.output_lease.is_none());
        assert!(state.dealer_mask.is_none());
    }
}

#[test]
fn tiled_o_skip_rejects_prior_issuance_with_identical_pin() {
    let budget = OwnedBudget::new(1 << 20).unwrap();
    let mut local = dealer(&budget, 1);
    let coefficients = [1; 896];
    let pin = tiled_pin(&local, &coefficients);
    let (context, [x0, stale_x1]) = root(&mut local, pin.context, &[1]);
    let (skip, [s0, stale_s1]) = tiled_skip(&mut local, pin, &[0; 896]);
    let (pending, [mut left, right]) =
        generated_tiled_projection_residual(&mut local, pin, LAYOUT, &coefficients, context, skip)
            .unwrap();
    left.evaluate_tiles(x0, s0, &mut || false).unwrap();
    assert!(pending.finish_pair([left, right]).is_err());

    let (context, [x0, _]) = root(&mut local, pin.context, &[1]);
    let (skip, [s0, _]) = tiled_skip(&mut local, pin, &[0; 896]);
    let (pending, [mut left, mut right]) =
        generated_tiled_projection_residual(&mut local, pin, LAYOUT, &coefficients, context, skip)
            .unwrap();
    let registry = Arc::clone(&left.shared);
    left.evaluate_tiles(x0, s0, &mut || false).unwrap();
    assert!(matches!(
        right.evaluate_tiles(stale_x1, stale_s1, &mut || false),
        Err(Error::Context)
    ));
    assert!(pending.finish_pair([left, right]).is_err());
    for slot in &registry.slots {
        let state = slot.state.lock().unwrap();
        assert!(state.pending.is_none());
        assert!(state.output_lease.is_none());
        assert!(state.dealer_mask.is_none());
    }
}

#[test]
fn tiled_o_skip_q24_low_bits_preserve_signed_floor_at_norm_edges() {
    let lo = -(1i128 << 31);
    let hi = (1i128 << 31) + 4095;
    assert!(fits_norm_q24(Interval {
        lower: lo,
        upper: hi + 1
    }));
    assert!(!fits_norm_q24(Interval {
        lower: lo - 1,
        upper: hi + 1
    }));
    assert!(!fits_norm_q24(Interval {
        lower: lo,
        upper: hi + 2
    }));
    for q24 in [lo, lo + 1, -4097, -4096, -4095, -1, 0, 4095, 4096, hi] {
        for dealer in [0, 1, mask(40), 1 << 40, mask(50)] {
            let common = dealer.wrapping_add(q24 as u64) & mask(50);
            let reduced = (common & mask(40)).wrapping_sub(dealer & mask(40)) & mask(40);
            let signed_q24 = i128::from(signed(reduced, 40));
            assert_eq!(signed_q24, q24);
            let expected_floor = q24 >> 12;
            assert_eq!(signed_q24.div_euclid(4096), expected_floor);
            assert!((-(1i128 << 19)..=1i128 << 19).contains(&expected_floor));
        }
    }
}
