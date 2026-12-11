use super::super::tests::{budgets, position};
use super::*;
use crate::masked_wire_reference::public_projection::residual_floor::row_energy::retained::generated_source_pair;
use crate::masked_wire_reference::typed::{
    approved_implementation, causal_softmax_bootstrap_bytes, causal_softmax_from_reserved,
    causal_softmax_resources,
    public_projection_residual::{generated_tiled_o_digest, generated_tiled_projection_residual},
    rmsnorm_down,
    rmsnorm_range_inputs::issuance_count,
    BoundRange, CausalSoftmaxSpec, CausalSoftmaxStepFor, CausalSoftmaxWorkLimit, CommonMaskedFor,
    DealerMaskFor, GeneratedAttentionValuesInputPin, GeneratedPinnedAttentionValuesMask,
    OwnedLocalDealer, Ring,
};
use crate::shared_allocation::{allocate, OwnedBudget, OwnedBudgetContext, MAX_ALLOCATION_BYTES};
use pllm_core::{
    edge_contract::{
        EdgeDescriptor, EdgeIdentity, Interpretation, Numeric, Representation, Shape,
        SourceIdentity,
    },
    streamed_matrix::MatrixLayout,
};
use std::mem::size_of;
use zeroize::Zeroizing;

const RESIDUAL: [u8; 32] = [5; 32];
const LAYOUT: MatrixLayout = MatrixLayout::OutputInput;
type C = OwnedBudgetContext;

#[test]
fn generated_typed_down_joins_original_q24_and_burns_on_refusal() {
    generated_typed_down(
        &[
            "none",
            "producer",
            "source",
            "row",
            "reissue",
            "weights",
            "last-frame",
        ],
        |joined, _, _| {
            let [mask_row, left, right] = joined.rows();
            for row in [left, right] {
                assert_eq!((row.binding, row.nonce), (mask_row.binding, mask_row.nonce));
                let q24 = signed(row.masks[1].wrapping_sub(mask_row.masks[1]) & mask(N), N);
                assert_eq!(q24, -8074);
                assert_eq!(q24 >> SHIFT, -2);
                assert_eq!((((-8073i64 >> SHIFT) << SHIFT) - 1) >> SHIFT, -3);
            }
        },
    );
}

#[test]
fn generated_typed_down_drops_backings_before_overlap_refund() {
    generated_typed_down(&["none"], |mut joined, budget, baseline| {
        let charged = budget.budget().used_bytes();
        assert!(charged > baseline);
        let sample = joined.sample_before_refund();
        assert!(joined.rows().iter().all(|row| row.masks.len() == WIDTH));
        assert_eq!(sample.get(), None);
        drop(joined);
        assert_eq!(sample.get(), Some(charged));
        assert_eq!(budget.budget().used_bytes(), baseline);
    });
}

fn generated_typed_down(
    faults: &[&str],
    inspect: impl Fn(rmsnorm_down::Completed<C>, &OwnedBudget, usize),
) {
    let first = position();
    let second = Position {
        operation: [71; 32],
        consumer: [72; 32],
        use_ordinal: first.use_ordinal + 1,
        ..first
    };
    let source = Sha256::digest(b"fixture/generated-qwen2-norm").into();
    let input_edges = |checkpoint, producer, row| {
        let source = SourceIdentity::new(checkpoint, [7; 32], approved_implementation());
        [producer, 16].map(|id| {
            EdgeDescriptor::new(
                EdgeIdentity::new(source, first.plan, [id; 32], [id + 16; 32], row),
                Shape::new(&[1]).unwrap(),
                Numeric::new(50, 24, Interpretation::Signed).unwrap(),
                Representation::CommonAdditiveMasked,
                None,
            )
            .unwrap()
        })
    };
    let mut weights = [0; WIDTH];
    weights[..2].copy_from_slice(&[32767, (-17i64 as u64) & mask(50)]);
    let mut skip_words = [0; WIDTH];
    skip_words[..2].copy_from_slice(&[3, -2]);
    let mut down = [0; WIDTH];
    down[1] = 1;
    let mut o_codes = [0u8; 2 * WIDTH];
    o_codes[..2].copy_from_slice(&32767i16.to_le_bytes());
    o_codes[2..4].copy_from_slice(&(-17i16).to_le_bytes());
    let mut down_codes = [0u8; 2 * WIDTH];
    down_codes[2..4].copy_from_slice(&1i16.to_le_bytes());
    let pin = range_gate::RangePin {
        phase: range_gate::Phase::Decode,
        projection: [12; 32],
        down_predecessor: [13; 32],
        o_q12: Sha256::digest(o_codes).into(),
        down_q12: Sha256::digest(down_codes).into(),
        down_inputs: 1,
        gate_up: [1, 1],
    };
    let roots = |dealer: &mut OwnedLocalDealer, [gate, up]: [EdgeDescriptor; 2]| {
        let make = |dealer: &mut OwnedLocalDealer, edge, value: i64| {
            dealer
                .prepare_root(
                    edge,
                    BoundRange::new(i128::from(value), i128::from(value) + 1).unwrap(),
                    pin.down_predecessor,
                )
                .unwrap()
                .encode(&[value])
                .unwrap()
        };
        let (gate, [g0, g1]) = make(dealer, gate, 1 << 24);
        let (up, [u0, u1]) = make(dealer, up, -4096);
        rmsnorm_down::Inputs {
            masks: [gate, up],
            values: [[g0, u0], [g1, u1]],
        }
    };
    assert_eq!(
        pllm_core::residual_silu_reference::Profile::new().evaluate(1 << 24, -4096),
        Ok(-1),
    );
    let edges = input_edges(source, 15, first.first_tensor_index);
    let typed = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let origin = typed.budget().used_bytes();
    let budgets = budgets();
    for &fault in faults {
        let (mut dealer, o, skip, [s0, s1]) =
            skip_roots(first, source, &typed, &weights, &skip_words);
        let mut original = Some(roots(&mut dealer, edges));
        let (context, [x0, x1]) =
            pinned_context(&mut dealer, &typed, o.context, -7, false).unwrap();
        let inputs = range_gate::Inputs { context, skip };
        let (expected, _) = pin
            .bind(first, &o, &dealer, &inputs.context, &inputs.skip)
            .unwrap();
        let (request, [mut left, mut right]) = range_gate::admit_retaining(
            &mut dealer,
            first,
            pin,
            expected,
            o,
            &weights,
            &down,
            inputs,
            budgets.each_ref(),
            second,
            Some((edges, &original.as_ref().unwrap().masks)),
        )
        .unwrap();
        left.evaluate_tiles(x0, s0, &mut || false).unwrap();
        right.evaluate_tiles(x1, s1, &mut || false).unwrap();
        let mut request = request.complete([left, right]).unwrap();
        let replacement = match fault {
            "producer" => roots(
                &mut dealer,
                input_edges(source, 17, first.first_tensor_index),
            ),
            "source" => {
                let other_source = [91; 32];
                let other_identity =
                    SourceIdentity::new(other_source, [7; 32], approved_implementation());
                let mut other =
                    OwnedLocalDealer::new(other_identity, first.plan, first.session, &typed)
                        .unwrap();
                roots(
                    &mut other,
                    input_edges(other_source, 15, first.first_tensor_index),
                )
            }
            "row" => roots(
                &mut dealer,
                input_edges(source, 15, first.first_tensor_index + 1),
            ),
            "reissue" => roots(&mut dealer, edges),
            _ => original.take().unwrap(),
        };
        drop(original);
        let mut runtime_weights = down;
        if fault == "weights" {
            runtime_weights.swap(0, 1);
        }
        let actual = request.join_down(
            &dealer,
            replacement,
            &runtime_weights,
            fault == "last-frame",
        );
        let retry = roots(&mut dealer, edges);
        assert!(matches!(
            request.join_down(&dealer, retry, &down, false),
            Err(Error::Consumed)
        ));
        assert!(
            budgets.iter().all(|budget| budget.used_bytes() == 0),
            "{fault}"
        );
        drop(dealer);
        if fault == "none" {
            inspect(actual.unwrap(), &typed, origin);
        } else {
            assert!(matches!(actual, Err(Error::Context)), "{fault}");
        }
        assert_eq!(typed.budget().used_bytes(), origin, "{fault}");
    }
}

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
    let (mut dealer, pin, skip, [skip0, skip1]) =
        skip_roots(position, checkpoint, budget, weights, skip);
    let (context, [x0, x1]) = dealer
        .prepare_root(pin.context, BoundRange::new(-7, -6).unwrap(), RESIDUAL)
        .unwrap()
        .encode(&[-7])
        .unwrap();
    let (pending, [mut left, mut right]) =
        generated_tiled_projection_residual(&mut dealer, pin, LAYOUT, weights, context, skip)
            .unwrap();
    left.evaluate_tiles(x0, skip0, &mut || false).unwrap();
    if right_ready {
        right.evaluate_tiles(x1, skip1, &mut || false).unwrap();
    }
    (pin, pending, [left, right])
}

fn skip_roots(
    position: Position,
    checkpoint: [u8; 32],
    budget: &OwnedBudget,
    weights: &[u64; WIDTH],
    skip: &[i64; WIDTH],
) -> (
    OwnedLocalDealer,
    GeneratedTiledProjectionResidualPin,
    [DealerMaskFor<C, Ring>; 4],
    [[CommonMaskedFor<C, Ring>; 4]; 2],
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
    let [(a, [a0, a1]), (b, [b0, b1]), (c, [c0, c1]), (d, [d0, d1])] = std::array::from_fn(|i| {
        dealer
            .prepare_root(pin.skip_tiles[i], BoundRange::new(-4, 5).unwrap(), RESIDUAL)
            .unwrap()
            .encode(&skip[256 * i..256 * i + spans[i]])
            .unwrap()
    });
    (
        dealer,
        pin,
        [a, b, c, d],
        [[a0, b0, c0, d0], [a1, b1, c1, d1]],
    )
}

fn pinned_context(
    dealer: &mut OwnedLocalDealer,
    budget: &OwnedBudget,
    context: EdgeDescriptor,
    value_min: i128,
    substitute_v: bool,
) -> Result<
    (
        GeneratedPinnedAttentionValuesMask<C>,
        [CommonMaskedFor<C, Ring>; 2],
    ),
    arithmetic::Error,
> {
    let identity = context.identity();
    let edge = |producer, wire, shape: &[usize]| {
        EdgeDescriptor::new(
            EdgeIdentity::new(
                identity.source(),
                identity.plan(),
                [producer; 32],
                [wire; 32],
                identity.first_tensor_index(),
            ),
            Shape::new(shape).unwrap(),
            context.numeric(),
            Representation::CommonAdditiveMasked,
            None,
        )
        .unwrap()
    };
    let operation = identity.producer();
    let spec = CausalSoftmaxSpec::checked(
        edge(40, 41, &[2]),
        edge(40, 42, &[2]),
        &[0, 1],
        [40; 32],
        operation,
    )
    .unwrap();
    let scores = budget
        .charge_external(2 * size_of::<i64>())
        .unwrap()
        .try_build(|budget| {
            let mut scores = allocate(2, budget)?;
            scores.extend([0i64, 0]);
            Ok(Zeroizing::new(scores))
        })
        .unwrap();
    let mut working = budget
        .charge_external(causal_softmax_bootstrap_bytes().unwrap())
        .unwrap();
    let quote = causal_softmax_resources(dealer, &spec, &scores, &working).unwrap();
    working.resize_payload(quote.total_reserved_bytes).unwrap();
    let (probability, control, [mut p0, mut p1]) = causal_softmax_from_reserved(
        dealer,
        spec,
        scores,
        working,
        CausalSoftmaxWorkLimit(quote.work.total),
    )
    .unwrap();
    let (mut a, mut b) = (
        p0.begin(&mut || false).unwrap(),
        p1.begin(&mut || false).unwrap(),
    );
    loop {
        match (a, b) {
            (CausalSoftmaxStepFor::Frame(left), CausalSoftmaxStepFor::Frame(right)) => {
                a = p0.advance(right.bytes().unwrap(), &mut || false).unwrap();
                b = p1.advance(left.bytes().unwrap(), &mut || false).unwrap();
            }
            (CausalSoftmaxStepFor::Ready, CausalSoftmaxStepFor::Ready) => break,
            _ => panic!("unpaired softmax steps"),
        }
    }
    let mut issue_v = || {
        dealer
            .prepare_root(
                edge(43, 44, &[2, 1]),
                BoundRange::new(value_min, -6).unwrap(),
                operation,
            )
            .unwrap()
            .encode(&[-7, -7])
            .unwrap()
    };
    let (value, roles) = issue_v();
    let pin =
        GeneratedAttentionValuesInputPin::from_owners(&probability, &value, context, RESIDUAL);
    let (value, [v0, v1]) = if substitute_v {
        issue_v()
    } else {
        (value, roles)
    };
    let before = issuance_count(dealer);
    let issued = pin.issue(dealer, probability, control, value);
    assert_eq!(issuance_count(dealer), before + u64::from(issued.is_ok()));
    let (pending, [mut left, mut right]) = issued?;
    let mut a = left.begin(p0.finish().unwrap(), v0, &mut || false).unwrap();
    let mut b = right
        .begin(p1.finish().unwrap(), v1, &mut || false)
        .unwrap();
    loop {
        match (
            left.advance(b.bytes().unwrap(), &mut || false).unwrap(),
            right.advance(a.bytes().unwrap(), &mut || false).unwrap(),
        ) {
            (Some(next_a), Some(next_b)) => (a, b) = (next_a, next_b),
            (None, None) => break,
            _ => panic!("unpaired AttentionValues steps"),
        }
    }
    Ok((
        pending.finish().unwrap(),
        [left.finish().unwrap(), right.finish().unwrap()],
    ))
}

#[test]
fn generated_rmsnorm_range_gate_binds_inputs_before_issuance() {
    let position = position();
    let source = Sha256::digest(b"fixture/generated-qwen2-norm").into();
    let typed = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let origin = typed.budget().used_bytes();
    let budgets = budgets();
    let mut o = [0i16; WIDTH];
    o[..2].copy_from_slice(&[32767, -17]);
    let mut down = [0i16; 2 * WIDTH];
    down[..2].copy_from_slice(&[31, -2]);
    let digest = |codes: &[i16]| -> [u8; 32] {
        Sha256::digest(
            codes
                .iter()
                .flat_map(|code| code.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .into()
    };
    let pin = range_gate::RangePin {
        phase: range_gate::Phase::Decode,
        projection: [12; 32],
        down_predecessor: [13; 32],
        o_q12: digest(&o),
        down_q12: digest(&down),
        down_inputs: 2,
        gate_up: [1, 1],
    };
    let weights = o.map(|code| code as u64 & mask(50));
    let down = down.map(|code| code as u64 & mask(N));
    let mut skip = [0; WIDTH];
    skip[..2].copy_from_slice(&[3, -2]);

    for fault in [
        "valid",
        "o-order",
        "down-order",
        "down-coefficient",
        "range",
        "cast",
        "predecessor",
        "phase",
        "request",
        "row",
        "v-owner",
        "mask",
        "bounds",
    ] {
        let context_min = if fault == "range" { -65536 } else { -7 };
        let mut weights = weights;
        if fault == "o-order" {
            // Build a self-consistent typed O schedule for the wrong order.
            // Only the independently derived source digest can reject it.
            weights.swap(0, 1);
        }
        let (mut dealer, mut o, skip_masks, [s0, s1]) =
            skip_roots(position, source, &typed, &weights, &skip);
        let context = pinned_context(
            &mut dealer,
            &typed,
            o.context,
            (context_min / 2).min(-7),
            fault == "v-owner",
        );
        if fault == "v-owner" {
            assert!(matches!(context, Err(arithmetic::Error::Context)));
            drop((dealer, skip_masks, s0, s1));
            assert_eq!(typed.budget().used_bytes(), origin);
            assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
            continue;
        }
        let (context, [x0, x1]) = context.unwrap();
        let mut inputs = range_gate::Inputs {
            context,
            skip: skip_masks,
        };
        let role_inputs = [(x0, s0), (x1, s1)];
        let (expected, _) = pin
            .bind(position, &o, &dealer, &inputs.context, &inputs.skip)
            .unwrap();
        let mut actual = pin;
        let mut position = position;
        let mut down = down;
        match fault {
            "down-order" => down.swap(0, 1),
            "down-coefficient" => down[1] = 2,
            "cast" => {
                o.context = EdgeDescriptor::new(
                    o.context.identity(),
                    o.context.shape(),
                    Numeric::new(50, 24, Interpretation::Signed).unwrap(),
                    Representation::CommonAdditiveMasked,
                    None,
                )
                .unwrap();
            }
            "predecessor" => actual.down_predecessor = [14; 32],
            "phase" => actual.phase = range_gate::Phase::Prefill,
            "request" => position.request = [15; 32],
            "row" => position.first_tensor_index += 1,
            "mask" => {
                let (replacement, _) =
                    pinned_context(&mut dealer, &typed, o.context, -7, false).unwrap();
                inputs.context = replacement;
            }
            "bounds" => actual.gate_up = [2, 1],
            "range" => {
                // O+skip alone fits, so the existing typed O preflight cannot
                // account for this refusal. The down envelope crosses the limit.
                let o_min = context_min * 32767 - 4 * 4096;
                let down_min = -(31 + 2) * 4096;
                assert!(o_min >= -(1 << 31));
                assert!(o_min + down_min < -(1 << 31));
            }
            "valid" | "o-order" => (),
            _ => unreachable!(),
        }
        let before = issuance_count(&dealer);
        let result = range_gate::admit(
            &mut dealer,
            position,
            actual,
            expected,
            o,
            &weights,
            &down,
            inputs,
            budgets.each_ref(),
        );
        if fault == "valid" {
            let (mut request, [mut left, mut right]) = result.unwrap();
            assert_eq!(issuance_count(&dealer), before + 4);
            let [(x0, s0), (x1, s1)] = role_inputs;
            left.evaluate_tiles(x0, s0, &mut || false).unwrap();
            right.evaluate_tiles(x1, s1, &mut || false).unwrap();
            let energy = request.execute([left, right]).unwrap();
            // The fixture runs O+skip only, with signed floors -56 + 3 and 0 - 2.
            for evaluator in &energy.evaluators {
                assert_eq!(
                    evaluator.word.wrapping_sub(*energy.dealer.mask) & (RING - 1),
                    GENERATED_ENERGY_GUARD + 53 * 53 + 2 * 2
                );
            }
        } else {
            let expected_error = if matches!(fault, "range" | "cast") {
                Error::Domain
            } else {
                Error::Context
            };
            assert!(
                matches!(result, Err(error) if error == expected_error),
                "{fault}"
            );
            assert_eq!(issuance_count(&dealer), before, "{fault}");
            drop(role_inputs);
        }
        drop(dealer);
        assert_eq!(typed.budget().used_bytes(), origin, "{fault}");
        assert!(
            budgets.iter().all(|budget| budget.used_bytes() == 0),
            "{fault}"
        );
    }
}

#[test]
fn distinct_source_range_admission_retains_unfloored_q24() {
    let first = position();
    let second = Position {
        operation: [71; 32],
        consumer: [72; 32],
        use_ordinal: first.use_ordinal + 1,
        ..first
    };
    // Exact generated BF16 [896,1] matrices, output-major. A single down
    // lane is also the complete tiled input axis. Hash raw bytes before cast.
    let decode = |first: u16, second, last, raw_pin: [u8; 32], bits| {
        let mut raw = [0u16; WIDTH];
        raw[0] = first;
        raw[1] = second;
        raw[WIDTH - 1] = last;
        generated_source_pair::decode_bf16(raw, raw_pin)
            .map(|code| i64::from(code) as u64 & mask(bits))
    };
    let weights = decode(
        0x3a40, 0xbb88, 0x3aa0,
        *b"\xf8\x88\x97\xec\xd1\x41\x98\x16\x2b\xfb\xed\x7e\x60\x7b\xe1\xff\x7d\x4a\xe3\xff\x30\x10\xe3\xd4\xe2\x19\xba\xfc\x7c\xc6\x17\x5b",
        50,
    );
    let down = decode(
        0x3bf8, 0xba00, 0xbae0,
        *b"\x79\x38\x97\xc7\x2f\x82\x95\x9b\x69\x69\x9a\x58\xe5\xed\x01\x9c\x31\xc1\x11\x5c\x42\xb8\x53\x2e\x54\x62\x43\xaf\x14\xfb\xe5\x13",
        N,
    );
    let typed = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let origin = typed.budget().used_bytes();
    let budgets = budgets();
    let source = Sha256::digest(b"fixture/generated-qwen2-norm").into();
    let pin = range_gate::RangePin::generated_source_pair(range_gate::Phase::Decode, [13; 32]);
    let mut skip_words = [0; WIDTH];
    skip_words[..2].copy_from_slice(&[3, -2]);
    for fault in [
        "none",
        "down-order",
        "skip-owner",
        "bounds",
        "first-request",
        "second-request",
        "source",
    ] {
        let foreign_source = [77; 32];
        let (mut dealer, o, skip, [s0, s1]) =
            skip_roots(first, source, &typed, &weights, &skip_words);
        let (context, [x0, x1]) =
            pinned_context(&mut dealer, &typed, o.context, -7, false).unwrap();
        let mut inputs = range_gate::Inputs { context, skip };
        let (expected, _) = pin
            .bind(first, &o, &dealer, &inputs.context, &inputs.skip)
            .unwrap();
        let mut proposed = pin;
        let mut runtime_down = down;
        let mut runtime_first = first;
        let mut runtime_second = second;
        let mut runtime_o = o;
        match fault {
            "down-order" => runtime_down.swap(0, 1),
            "skip-owner" => {
                let (foreign, _) = dealer
                    .prepare_root(o.skip_tiles[0], BoundRange::new(-4, 5).unwrap(), RESIDUAL)
                    .unwrap()
                    .encode(&skip_words[..256])
                    .unwrap();
                inputs.skip[0] = foreign;
            }
            "bounds" => proposed.gate_up = [1, 1],
            "first-request" => {
                runtime_first.request = [76; 32];
                runtime_second.request = runtime_first.request;
            }
            "second-request" => runtime_second.request = [76; 32],
            "source" => {
                let (_, foreign, _, _) =
                    skip_roots(first, foreign_source, &typed, &weights, &skip_words);
                runtime_o = foreign;
            }
            _ => (),
        }
        let before = issuance_count(&dealer);
        let admitted = range_gate::admit_retaining(
            &mut dealer,
            runtime_first,
            proposed,
            expected,
            runtime_o,
            &weights,
            &runtime_down,
            inputs,
            budgets.each_ref(),
            runtime_second,
            None,
        );
        if fault == "none" {
            let (request, [mut left, mut right]) = admitted.unwrap();
            left.evaluate_tiles(x0, s0, &mut || false).unwrap();
            right.evaluate_tiles(x1, s1, &mut || false).unwrap();
            let mut completed = request.complete([left, right]).unwrap();
            assert_eq!(issuance_count(&dealer), before + 4);
            let witness = completed.witness().unwrap();
            let schedule = retention::Schedule::check(first, second, expected).unwrap();
            let ready = completed.take_for_assertion(schedule, &witness).unwrap();
            let schedule_bytes =
                ready.assert_deferred_down(second, generated_source_pair::CERTIFICATE);
            let [mask_row, left, right] = ready.rows();
            for evaluator in [left, right] {
                for (lane, q24) in [(0, 12_267), (1, -8_073), (WIDTH - 1, -35)] {
                    let word = evaluator.2.masks[lane].wrapping_sub(mask_row.2.masks[lane]);
                    assert_eq!(signed(word & mask(N), N), q24);
                }
            }
            let [[dealer, left, right], refunded] = retention::observe_refund(|| drop(ready));
            let attempt = size_of::<Attempt<'_, C>>();
            assert_eq!(
                [dealer, left, right],
                [attempt + schedule_bytes + 7168, 7168, 7168]
            );
            assert_eq!(refunded, [attempt + schedule_bytes, 0, 0]);
        } else {
            assert!(matches!(admitted, Err(Error::Context)), "{fault}");
            assert_eq!(issuance_count(&dealer), before, "{fault}");
            drop((x0, x1, s0, s1));
        }
        drop(dealer);
        assert_eq!(typed.budget().used_bytes(), origin);
        assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
    }
}

#[test]
fn generated_q24_retention_borrows_then_moves_original_owners() {
    let first = position();
    let second = Position {
        operation: [71; 32],
        consumer: [72; 32],
        use_ordinal: first.use_ordinal + 1,
        ..first
    };
    let source = Sha256::digest(b"fixture/generated-qwen2-norm").into();
    let typed = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let origin = typed.budget().used_bytes();
    let budgets = budgets();
    let mut weights = [0; WIDTH];
    weights[..2].copy_from_slice(&[32767, (-17i64 as u64) & mask(50)]);
    let mut skip = [0; WIDTH];
    skip[..2].copy_from_slice(&[3, -2]);
    let down = [0; 2 * WIDTH];
    let mut codes = [0u8; 2 * WIDTH];
    codes[..2].copy_from_slice(&32767i16.to_le_bytes());
    codes[2..4].copy_from_slice(&(-17i16).to_le_bytes());
    let pin = range_gate::RangePin {
        phase: range_gate::Phase::Decode,
        projection: [12; 32],
        down_predecessor: [13; 32],
        o_q12: Sha256::digest(codes).into(),
        down_q12: Sha256::digest([0; 4 * WIDTH]).into(),
        down_inputs: 2,
        gate_up: [1, 1],
    };
    let run = |retain, swap_roles| {
        let (mut dealer, o, skip, [s0, s1]) = skip_roots(first, source, &typed, &weights, &skip);
        let (context, [x0, x1]) =
            pinned_context(&mut dealer, &typed, o.context, -7, false).unwrap();
        let inputs = range_gate::Inputs { context, skip };
        let (expected, _) = pin
            .bind(first, &o, &dealer, &inputs.context, &inputs.skip)
            .unwrap();
        let prefill = range_gate::RangePin {
            phase: range_gate::Phase::Prefill,
            ..pin
        };
        let (wrong_phase, _) = prefill
            .bind(first, &o, &dealer, &inputs.context, &inputs.skip)
            .unwrap();
        let before = issuance_count(&dealer);
        let evaluate = |roles: &mut [ProjectionResidualRole<'_, C, 4>; 2]| {
            let [left, right] = roles;
            left.evaluate_tiles(x0, s0, &mut || false).unwrap();
            right.evaluate_tiles(x1, s1, &mut || false).unwrap();
        };
        if retain {
            let (request, mut roles) = range_gate::admit_retaining(
                &mut dealer,
                first,
                pin,
                expected,
                o,
                &weights,
                &down,
                inputs,
                budgets.each_ref(),
                second,
                None,
            )
            .unwrap();
            evaluate(&mut roles);
            if swap_roles {
                roles.swap(0, 1);
            }
            let result = request.complete(roles);
            assert_eq!(issuance_count(&dealer), before + 4);
            (
                result.map(Some),
                expected,
                wrong_phase,
                budgets.each_ref().map(|budget| budget.used_bytes()),
            )
        } else {
            let (mut request, mut roles) = range_gate::admit(
                &mut dealer,
                first,
                pin,
                expected,
                o,
                &weights,
                &down,
                inputs,
                budgets.each_ref(),
            )
            .unwrap();
            evaluate(&mut roles);
            let energy = request.execute(roles).unwrap();
            assert_eq!(issuance_count(&dealer), before + 4);
            let used = budgets.each_ref().map(|budget| budget.used_bytes());
            drop(energy);
            (Ok(None), expected, wrong_phase, used)
        }
    };
    let check_retired = || {
        assert_eq!(typed.budget().used_bytes(), origin);
        assert!(budgets.iter().all(|budget| budget.used_bytes() == 0));
    };
    let check_refund = |[before, after]: [[usize; 3]; 2]| {
        let attempt = size_of::<Attempt<'_, C>>();
        assert_eq!(before, [attempt + 7168, 7168, 7168]);
        assert_eq!(after, [attempt, 0, 0]);
        check_retired();
    };
    let schedule = |expected| retention::Schedule::check(first, second, expected).unwrap();
    let (legacy, _, _, legacy_used) = run(false, false);
    assert!(legacy.unwrap().is_none());
    let legacy_traffic = PAIR_TRAFFIC.with(|traffic| traffic.get());
    assert!(legacy_traffic.into_iter().all(|count| count > 0));
    check_retired();
    let (result, expected, _, retained_used) = run(true, false);
    let mut completed = result.unwrap().unwrap();
    assert_eq!(PAIR_TRAFFIC.with(|traffic| traffic.get()), legacy_traffic);
    assert_eq!(
        retained_used,
        [
            legacy_used[0] + 7168 + size_of::<Attempt<'_, C>>(),
            legacy_used[1] + 7168,
            legacy_used[2] + 7168
        ],
    );
    let predecessor = completed.witness().unwrap();
    let ready = completed
        .take_for_assertion(schedule(expected), &predecessor)
        .unwrap();
    assert_eq!(
        budgets.each_ref().map(|budget| budget.used_bytes()),
        retained_used
    );
    let [dealer, left, right] = ready.rows();
    for ((_, _, row), address) in ready.rows().iter().zip(ready.addresses) {
        assert_eq!(row.masks.as_ptr() as usize, address);
        assert_eq!(row.masks.len() * size_of::<u64>(), 7168);
    }
    for (evaluator, (_, _, row)) in ready.energy.evaluators.iter().zip([left, right]) {
        assert_eq!(
            evaluator.word.wrapping_sub(*ready.energy.dealer.mask) & (RING - 1),
            GENERATED_ENERGY_GUARD + 53 * 53 + 2 * 2,
        );
        let original = signed(row.masks[1].wrapping_sub(dealer.2.masks[1]) & mask(N), N);
        assert_eq!(original, -8073);
        assert_eq!(original - 1, -8074);
        assert_eq!(((original >> SHIFT) << SHIFT) - 1, -8193);
    }
    assert!(matches!(
        completed.take_for_assertion(schedule(expected), &predecessor),
        Err(Error::Consumed)
    ));
    assert_eq!(PAIR_TRAFFIC.with(|traffic| traffic.get()), legacy_traffic);
    check_refund(retention::observe_refund(|| drop(ready)));

    let (original, expected, _, _) = run(true, false);
    let (replacement, _, _, _) = run(true, false);
    let mut original = original.unwrap().unwrap();
    let replacement = replacement.unwrap().unwrap();
    let foreign = replacement.witness().unwrap();
    drop(replacement);
    assert_ne!(original.witness().unwrap().nonce, foreign.nonce);
    assert!(matches!(
        original.take_for_assertion(schedule(expected), &foreign),
        Err(Error::Context)
    ));
    assert!(matches!(
        original.take_for_assertion(schedule(expected), &predecessor),
        Err(Error::Consumed)
    ));
    check_retired();

    for wrong in [
        Position {
            request: [81; 32],
            ..second
        },
        Position {
            first_tensor_index: second.first_tensor_index + 1,
            ..second
        },
        Position {
            use_ordinal: second.use_ordinal + 1,
            ..second
        },
    ] {
        assert!(matches!(
            retention::Schedule::check(first, wrong, expected),
            Err(Error::Context)
        ));
    }
    let (result, expected, wrong_phase, _) = run(true, false);
    let mut completed = result.unwrap().unwrap();
    let witness = completed.witness().unwrap();
    assert!(matches!(
        completed.take_for_assertion(schedule(wrong_phase), &witness),
        Err(Error::Context)
    ));
    assert!(matches!(
        completed.take_for_assertion(schedule(expected), &witness),
        Err(Error::Consumed)
    ));
    check_retired();

    DROP_COMPLETION.with(|drop| drop.set(true));
    check_refund(retention::observe_refund(|| {
        assert!(matches!(run(true, false).0, Err(Error::Context)));
    }));
    assert!(matches!(run(true, true).0, Err(Error::Context)));
    check_retired();
    drop(run(true, false).0.unwrap().unwrap());
    check_retired();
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
