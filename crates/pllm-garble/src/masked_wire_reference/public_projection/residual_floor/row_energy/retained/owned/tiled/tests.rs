use super::super::tests::{budgets, position};
use super::*;
use crate::masked_wire_reference::typed::{
    approved_implementation,
    public_projection_residual::{generated_tiled_o_digest, generated_tiled_projection_residual},
    BoundRange, OwnedLocalDealer,
};
use crate::shared_allocation::{OwnedBudget, OwnedBudgetContext};
use pllm_core::{
    edge_contract::{
        EdgeDescriptor, EdgeIdentity, Interpretation, Numeric, Representation, Shape,
        SourceIdentity,
    },
    streamed_matrix::MatrixLayout,
};

const RESIDUAL: [u8; 32] = [5; 32];
const LAYOUT: MatrixLayout = MatrixLayout::OutputInput;
type C = OwnedBudgetContext;

fn producer<'w>(
    position: Position,
    budget: &OwnedBudget,
    weights: &'w [u64; WIDTH],
    skip: &[i64; WIDTH],
    right_ready: bool,
) -> (
    GeneratedTiledProjectionResidualPin,
    ProjectionResidualDealer<C, 4>,
    [ProjectionResidualRole<'w, C, 4>; 2],
) {
    producer_at_source(position, [6; 32], budget, weights, skip, right_ready)
}

pub(in super::super) fn producer_at_source<'w>(
    position: Position,
    checkpoint: [u8; 32],
    budget: &OwnedBudget,
    weights: &'w [u64; WIDTH],
    skip: &[i64; WIDTH],
    right_ready: bool,
) -> (
    GeneratedTiledProjectionResidualPin,
    ProjectionResidualDealer<C, 4>,
    [ProjectionResidualRole<'w, C, 4>; 2],
) {
    let source = SourceIdentity::new(checkpoint, [7; 32], approved_implementation());
    let mut dealer =
        OwnedLocalDealer::new(source, position.plan, position.session, budget).unwrap();
    let edge = |producer, wire, first, lanes, fractional_bits| {
        EdgeDescriptor::new(
            EdgeIdentity::new(source, position.plan, [producer; 32], [wire; 32], first),
            Shape::new(&[lanes]).unwrap(),
            Numeric::new(50, fractional_bits, Interpretation::Signed).unwrap(),
            Representation::CommonAdditiveMasked,
            None,
        )
        .unwrap()
    };
    let spans = [256, 256, 256, 128];
    let first = |i| position.first_tensor_index + (256 * i) as u64;
    let pin = GeneratedTiledProjectionResidualPin {
        session: position.session,
        context: edge(8, 9, 3, 1, 12),
        skip_tiles: std::array::from_fn(|i| edge(10, 20 + i as u8, first(i), spans[i], 12)),
        output_tiles: std::array::from_fn(|i| edge(5, 30 + i as u8, first(i), spans[i], 24)),
        projection_operation: [11; 32],
        operands: [[10; 32], [11; 32]],
        recipient: position.operation,
        coefficients: generated_tiled_o_digest(LAYOUT, weights).unwrap(),
    };
    let (context, [x0, x1]) = dealer
        .prepare_root(pin.context, BoundRange::new(-7, -6).unwrap(), RESIDUAL)
        .unwrap()
        .encode(&[-7])
        .unwrap();
    let [(a, [a0, a1]), (b, [b0, b1]), (c, [c0, c1]), (d, [d0, d1])] = std::array::from_fn(|i| {
        dealer
            .prepare_root(pin.skip_tiles[i], BoundRange::new(-4, 5).unwrap(), RESIDUAL)
            .unwrap()
            .encode(&skip[256 * i..256 * i + spans[i]])
            .unwrap()
    });
    let (pending, [mut left, mut right]) = generated_tiled_projection_residual(
        &mut dealer,
        pin,
        LAYOUT,
        weights,
        context,
        [a, b, c, d],
    )
    .unwrap();
    left.evaluate_tiles(x0, [a0, b0, c0, d0], &mut || false)
        .unwrap();
    if right_ready {
        right
            .evaluate_tiles(x1, [a1, b1, c1, d1], &mut || false)
            .unwrap();
    }
    (pin, pending, [left, right])
}

#[test]
fn tiled_q24_ingress_matches_floor_and_energy_oracle() {
    let position = position();
    let typed_budget = OwnedBudget::new(1 << 20).unwrap();
    let budgets = budgets();
    let weights: [i64; WIDTH] = std::array::from_fn(|i| i as i64 * 4099 - 1_820_321);
    let ring_weights = weights.map(|weight| weight as u64 & ((1 << 50) - 1));
    let skip = std::array::from_fn(|i| (i % 9) as i64 - 4);
    let (pin, pending, roles) = producer(position, &typed_budget, &ring_weights, &skip, true);
    let mut request =
        LocalTiledNormRequest::admit(position, &pin, pending, budgets.each_ref()).unwrap();
    let output = request.execute(roles).unwrap();
    let expected: [i128; WIDTH] = std::array::from_fn(|i| {
        (-7 * i128::from(weights[i]) + 4096 * i128::from(skip[i])).div_euclid(4096)
    });
    let energy = 15_032 + expected.iter().map(|x| (x * x) as u64).sum::<u64>();
    for evaluator in &output.evaluators {
        assert_eq!(
            evaluator.word.wrapping_sub(*output.dealer.mask) & (RING - 1),
            energy
        );
        let floors: Vec<_> = evaluator
            .floors
            .tiles
            .iter()
            .zip(&output.dealer.floors.tiles)
            .flat_map(|(values, masks)| values.values().iter().zip(masks.values()))
            .map(|(&value, &mask)| i128::from(signed(value.wrapping_sub(mask) & (RING - 1), 50)))
            .collect();
        assert_eq!(floors, expected);
    }
    drop(output);
    assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
}

#[test]
fn tiled_q24_ingress_rejects_foreign_schedule_and_roles() {
    let position = position();
    let typed_budget = OwnedBudget::new(1 << 20).unwrap();
    let budgets = budgets();
    let w = [1; WIDTH];
    let skip = [0; WIDTH];
    for fault in 0..4 {
        let (mut pin, pending, roles) = producer(position, &typed_budget, &w, &skip, true);
        let mut wrong = position;
        match fault {
            0 => wrong.session = [99; 32],
            1 => wrong.first_tensor_index += 1,
            2 => wrong.operation = [99; 32],
            3 => pin.coefficients = [99; 32],
            _ => unreachable!(),
        }
        assert!(matches!(
            LocalTiledNormRequest::admit(wrong, &pin, pending, budgets.each_ref()),
            Err(Error::Context)
        ));
        drop(roles);
    }
    let (pin, pending, [left, right]) = producer(position, &typed_budget, &w, &skip, true);
    let mut request =
        LocalTiledNormRequest::admit(position, &pin, pending, budgets.each_ref()).unwrap();
    assert!(matches!(
        request.execute([right, left]),
        Err(Error::Context)
    ));
    let (pin, pending, original_roles) = producer(position, &typed_budget, &w, &skip, true);
    let (_, foreign, foreign_roles) = producer(position, &typed_budget, &w, &skip, true);
    let mut request =
        LocalTiledNormRequest::admit(position, &pin, pending, budgets.each_ref()).unwrap();
    assert!(matches!(
        request.execute(foreign_roles),
        Err(Error::Context)
    ));
    drop((original_roles, foreign));
    assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
}

#[test]
fn tiled_q24_ingress_missing_typed_or_final_norm_receipt_releases_nothing() {
    let position = position();
    let typed_budget = OwnedBudget::new(1 << 20).unwrap();
    let budgets = budgets();
    let w = [1; WIDTH];
    let skip = [0; WIDTH];
    for late in [false, true] {
        let (pin, pending, roles) = producer(position, &typed_budget, &w, &skip, late);
        let mut request =
            LocalTiledNormRequest::admit(position, &pin, pending, budgets.each_ref()).unwrap();
        DROP_COMPLETION.with(|drop| drop.set(late));
        let error = request.execute(roles).err().unwrap();
        assert_eq!(
            error,
            if late {
                Error::Context
            } else {
                Error::Consumed
            }
        );
        let (_, pending, roles) = producer(position, &typed_budget, &w, &skip, true);
        assert!(matches!(request.execute(roles), Err(Error::Consumed)));
        drop(pending);
        assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
    }
}
