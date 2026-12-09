use super::*;
use crate::fusefss_backend::{composition::wire::ImportGuard, wire::ENVELOPE_BYTES};

const FULL_RING: InputRange = InputRange {
    min: -(1 << 49),
    max: (1 << 49) - 1,
};
const SHIFT: u8 = 12;

fn evaluate(dealer: &Plan<'_>, workers: [&Plan<'_>; 2], raw: [u64; 2]) -> u64 {
    let ctx = context(dealer);
    let resources = dealer.resources();
    let quotes = workers.map(|p| p.transport_resources(1, resources.secret_steps).unwrap());
    assert!(workers.iter().all(|p| p.digest() == dealer.digest()));
    let [mut left_guard, mut right_guard] =
        workers.map(|p| ImportGuard::new(resources.secret_steps, p.lease.budget).unwrap());
    let mut left = workers[0].runtime(0, ctx, &raw[..1]).unwrap();
    let mut right = workers[1].runtime(1, ctx, &raw[1..]).unwrap();
    let mut events = (left.poll().unwrap(), right.poll().unwrap());
    let mut packets = 0;
    let mut frames = 0;
    let mut frame_bytes = 0;
    let mut packet_bytes = 0;
    let mut last_nonce = None;
    loop {
        events = match events {
            (Event::NeedMaterial { pc: a }, Event::NeedMaterial { pc: b }) => {
                assert_eq!(a, b);
                let bound = dealer.step_transport_resources(a).unwrap();
                let [pa, pb] = dealer
                    .issue_step(a, ctx)
                    .unwrap()
                    .map(|m| m.export_packet().unwrap());
                assert_eq!(pa.nonce(), pb.nonce());
                assert_ne!(last_nonce.replace(pa.nonce()), Some(pa.nonce()));
                for packet in [&pa, &pb] {
                    assert_eq!(packet.as_bytes().len(), bound.packet_bytes_bound);
                    packet_bytes += packet.as_bytes().len();
                    packets += 1;
                }
                let ma = workers[0]
                    .import_step_bytes(a, ctx, 0, pa.nonce(), pa.as_bytes(), &mut left_guard)
                    .unwrap();
                let mb = workers[1]
                    .import_step_bytes(b, ctx, 1, pb.nonce(), pb.as_bytes(), &mut right_guard)
                    .unwrap();
                assert!(workers[0]
                    .import_step_bytes(a, ctx, 0, pa.nonce(), pa.as_bytes(), &mut left_guard)
                    .is_err());
                drop((pa, pb));
                assert_eq!(
                    dealer.lease.budget.used_bytes(),
                    resources.plan_reservation_bytes
                );
                (left.feed(ma).unwrap(), right.feed(mb).unwrap())
            }
            (Event::Frame(a), Event::Frame(b)) => {
                frame_bytes += a.as_bytes().len() + b.as_bytes().len();
                frames += 2;
                (
                    left.advance(b.as_bytes()).unwrap(),
                    right.advance(a.as_bytes()).unwrap(),
                )
            }
            (Event::Output(a), Event::Output(b)) => {
                assert_eq!(packets, 2 * resources.secret_steps);
                assert_eq!(
                    packet_bytes,
                    2 * quotes[0].cumulative_packet_bytes_per_party_bound
                );
                assert_eq!(
                    packet_bytes - packets * ENVELOPE_BYTES,
                    resources.private_material_bytes_total
                );
                assert_eq!(frames, resources.frames_total);
                assert_eq!(frame_bytes, resources.frame_bytes_total);
                assert!(left.is_consumed() && right.is_consumed());
                assert!(left.poll().is_err() && right.poll().is_err());
                assert_eq!(a.shares().len(), 1);
                assert_eq!(b.shares().len(), 1);
                return a.shares()[0].wrapping_add(b.shares()[0]) & MASK;
            }
            _ => panic!("asymmetric floor execution"),
        };
        for (plan, quote) in workers.iter().zip(quotes) {
            assert!(plan.lease.budget.used_bytes() <= quote.combined_worker_reservation_bytes);
        }
    }
}

#[test]
fn signed_floor_wire_differential_and_paid_costs() {
    let budgets = std::array::from_fn::<_, 3, _>(|_| Budget::new(MAX_ALLOCATION_BYTES).unwrap());
    let mut digests = Vec::new();
    for (mode, expected) in [
        (SignedFloorMode::Ars, [3352, 3592, 2, 176, 101]),
        (SignedFloorMode::TrThenSignExtend, [2760, 3240, 4, 352, 90]),
    ] {
        let [dealer, left, right] = budgets.each_ref().map(|budget| {
            let (plan, metadata) =
                floor_with_mode(binding(), FULL_RING, SHIFT, mode, budget).unwrap();
            assert_eq!(metadata.range, range(-(1 << 37), (1 << 37) - 1));
            assert_eq!(plan.output_bits(0).unwrap(), 50);
            plan
        });
        digests.push(dealer.digest());
        let resources = dealer.resources();
        let transport = dealer
            .transport_resources(1, resources.secret_steps)
            .unwrap();
        assert_eq!(
            [
                resources.private_material_bytes_total,
                2 * transport.cumulative_packet_bytes_per_party_bound,
                resources.frames_total,
                resources.frame_bytes_total,
                resources.cumulative_work,
            ],
            expected
        );
        for x in [
            FULL_RING.min,
            FULL_RING.min + 1,
            -4097,
            -4096,
            -4095,
            -1,
            0,
            1,
            4095,
            4096,
            4097,
            FULL_RING.max,
        ] {
            // Model local signed projection arithmetic on both shares, including
            // machine-word multiplication and ring wrap when shares recombine.
            let left_input = MASK - 1;
            let right_input = word(x).wrapping_sub(left_input) & MASK;
            let raw = [left_input, right_input].map(|share| share.wrapping_mul(u64::MAX) & MASK);
            let ring = 1i128 << 50;
            let centered = (-i128::from(x) + ring / 2).rem_euclid(ring) - ring / 2;
            let expected_pre_bias = centered.div_euclid(4096) as i64;
            let pre_bias = evaluate(&dealer, [&left, &right], raw);
            assert_eq!(pre_bias, word(expected_pre_bias));
            assert_eq!(
                pre_bias.wrapping_add(word(-7)) & MASK,
                word(expected_pre_bias - 7)
            );
        }
        if mode == SignedFloorMode::Ars {
            let legacy = floor(binding(), FULL_RING, SHIFT, &budgets[0]).unwrap().0;
            assert_eq!(legacy.digest(), dealer.digest());
        }
        drop((dealer, left, right));
        assert!(budgets.iter().all(|b| b.used_bytes() == 0));
    }
    assert_ne!(digests[0], digests[1]);
}

#[test]
fn signed_floor_split_rejects_wrong_step_burns_and_retires() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let plan = floor_with_mode(
        binding(),
        FULL_RING,
        SHIFT,
        SignedFloorMode::TrThenSignExtend,
        &budget,
    )
    .unwrap()
    .0;
    let ctx = context(&plan);
    let mut steps = plan.material_steps();
    let tr = steps.next().unwrap();
    let extend = steps.next().unwrap();
    assert!(steps.next().is_none());
    drop(steps);
    let [a, b] = plan.issue_step(tr, ctx).unwrap();
    let packet = a.export_packet().unwrap();
    let mut guard = ImportGuard::new(2, &budget).unwrap();
    assert!(plan
        .import_step_bytes(
            extend,
            ctx,
            0,
            packet.nonce(),
            packet.as_bytes(),
            &mut guard
        )
        .is_err());
    assert!(plan
        .import_step_bytes(tr, ctx, 0, packet.nonce(), packet.as_bytes(), &mut guard)
        .is_err());

    let [a, other_role] = plan.issue_step(extend, ctx).unwrap();
    let mut runtime = plan.runtime(0, ctx, &[0]).unwrap();
    assert!(matches!(runtime.poll().unwrap(), Event::NeedMaterial { pc } if pc == tr));
    assert!(runtime.feed(a).is_err());
    assert!(runtime.is_consumed());
    assert!(matches!(runtime.poll(), Err(Error::Consumed)));
    drop((runtime, guard, packet, b, other_role));
    assert_eq!(budget.used_bytes(), plan.resources().plan_reservation_bytes);
    drop(plan);
    assert_eq!(budget.used_bytes(), 0);
}
