use super::*;
use reference_comparison::{PreparationRequest, prepare_import, issue_reference, layout_quote};
use predicates::typed_comparison as tc;
use crate::fusefss_backend::wire::ImportGuard;

fn context(epoch: u8) -> Context {
    Context { plan: [1; 32], session: [epoch; 32], operation: [3; 32], first_tensor_index: 7 }
}
fn request(base: Context, pc: usize, role: u8, nonce: [u8; 32]) -> PreparationRequest {
    PreparationRequest { base, provenance: tc::Provenance {
        source_digest: [7; 32], profile_digest: [8; 32],
    }, pc, role, nonce }
}
fn mixed(budget: &Budget) -> Plan<'_> {
    let mut b = Builder::new([7; 32], b"reference-mixed", &[5, 50], budget).unwrap();
    let yes = b.constant(50, 17).unwrap();
    let no = b.constant(50, 23).unwrap();
    let q = b.reference_comparison(0, false, 7).unwrap();
    let bit = b.b2a(q, 50).unwrap();
    let selected = b.select(bit, yes, no).unwrap();
    let legacy = b.lt_unsigned_xor(0, 9).unwrap();
    let gelu = b.gelu(1).unwrap();
    b.finish(&[q.0, bit, selected, legacy.0, gelu]).unwrap()
}
fn edge(budget: &Budget, k: u8, signed: bool, threshold: i64) -> Plan<'_> {
    let mut b = Builder::new([7; 32], b"reference-edge", &[k], budget).unwrap();
    b.constant(k, 0).unwrap();
    let q = b.reference_comparison(0, signed, threshold).unwrap();
    let bit = b.b2a(q, 50).unwrap();
    assert_eq!((b.registers[q.0].bits, b.registers[q.0].domain), (1, Domain::Xor));
    assert_eq!((b.registers[bit].bits, b.registers[bit].domain), (50, Domain::Bit));
    b.finish(&[q.0, bit]).unwrap()
}

// Test-only real event loop, following wire_tests. No production provider,
// evaluator, request-construction authority, or private native observer.
fn transported<'a, P: std::ops::Deref<Target = Plan<'a>>>(
    dp: &Plan<'a>, pa: &Plan<'a>, pb: &Plan<'a>, base: Context, flip: bool,
    mut a: Engine<'a, P>, mut b: Engine<'a, P>)
    -> ([Output<'a>; 2], [Vec<Frame<'a>>; 2], usize, usize) {
    assert_eq!(dp.digest(), pa.digest());
    assert_eq!(pa.digest(), pb.digest());
    let plans = [pa, pb];
    let mut ga = ImportGuard::new(pa.material_steps().count(), pa.lease.budget).unwrap();
    let mut gb = ImportGuard::new(pb.material_steps().count(), pb.lease.budget).unwrap();
    let mut events = (a.poll().unwrap(), b.poll().unwrap());
    let mut frames: [Vec<Frame<'a>>; 2] = [Vec::new(), Vec::new()];
    let (mut feed_count, mut advance_count) = (0, 0);
    let mut current_reference = false;
    let q = layout_quote().unwrap();
    assert_eq!(q.runtime, 0);
    for (plan, engine) in [(pa, &a), (pb, &b)] {
        assert!(plan.code.iter().any(|i| matches!(i, Instruction::ReferenceComparison(..))));
        let owner = owner_bytes(plan.registers.len(), plan.output_count())
            + plan.resources.frames_per_party * q.frame + q.output;
        assert_eq!(plan.resources.register_owner_bytes_per_party, owner);
        assert_eq!(engine.lease.bytes, owner);
    }
    loop {
        events = match events {
            (Event::NeedMaterial { pc: x }, Event::NeedMaterial { pc: y }) => {
                assert_eq!(x, y);
                let instruction = dp.instruction(x).unwrap();
                current_reference = matches!(instruction, Instruction::ReferenceComparison(..));
                let [ma, mb] = if current_reference {
                    assert!(x > 0);
                    let issued = issue_reference(dp, &request(base, x, 0, [99; 32]), dp.lease.budget);
                    issued.unwrap()
                } else { dp.issue_step(x, base).unwrap() };
                let packets = [ma.export_packet().unwrap(), mb.export_packet().unwrap()];
                let mut imported = Vec::new();
                for (role, packet) in packets.into_iter().enumerate() {
                    let guard = if role == 0 { &mut ga } else { &mut gb };
                    let p = plans[role];
                    let nonce = packet.nonce();
                    let use_bytes = (role == 0) ^ flip;
                    let material = if current_reference {
                        assert_eq!(packet.as_bytes()[8], 6);
                        let req = request(base, x, role as u8, nonce);
                        let preparation = prepare_import(p, &req, p.lease.budget);
                        let prepared = preparation.unwrap();
                        let imported = if use_bytes { prepared.import_bytes(packet.as_bytes(), guard) }
                            else { prepared.import_packet(packet, guard) };
                        imported.unwrap()
                    } else {
                        let expected_kind = match instruction {
                            Instruction::Convert(..) | Instruction::Select(..) => 2,
                            Instruction::Predicate(..) => 4,
                            Instruction::Gelu(..) => 1,
                            _ => panic!("unexpected fixture instruction"),
                        };
                        assert_eq!(packet.as_bytes()[8], expected_kind);
                        if use_bytes { p.import_step_bytes(x, base, role as u8, nonce,
                            packet.as_bytes(), guard).unwrap() }
                        else { p.import_step(x, base, role as u8, nonce, packet, guard).unwrap() }
                    };
                    assert_eq!(material.plan, p.digest());
                    assert_eq!((material.pc, material.role), (x, role as u8));
                    assert_eq!(material.operation, p.step_context(base, x).operation);
                    assert_ne!(material.operation, p.step_context(p.step_context(base, x), x).operation);
                    imported.push(material);
                }
                let mb = imported.pop().unwrap();
                let ma = imported.pop().unwrap();
                let old = (a.lease.bytes, b.lease.bytes);
                let ea = a.feed_result(Ok(ma)).unwrap();
                let eb = b.feed_result(Ok(mb)).unwrap();
                assert_eq!((a.lease.bytes, b.lease.bytes), (old.0 - q.frame, old.1 - q.frame));
                feed_count += 1;
                (ea, eb)
            }
            (Event::Frame(fa), Event::Frame(fb)) => {
                for f in [&fa, &fb] {
                    let native = f.as_bytes().len() + if current_reference { size_of::<Frame<'_>>() } else { 0 };
                    assert_eq!(f._lease.bytes, native + q.frame);
                }
                let old = (a.lease.bytes, b.lease.bytes);
                let next = (a.advance(fb.as_bytes()).unwrap(), b.advance(fa.as_bytes()).unwrap());
                match (&next.0, &next.1) {
                    (Event::Frame(_), Event::Frame(_)) => {
                        assert_eq!((a.lease.bytes, b.lease.bytes), (old.0 - q.frame, old.1 - q.frame));
                        advance_count += 1;
                    }
                    _ => {}
                }
                frames[0].push(fa);
                frames[1].push(fb);
                next
            }
            (Event::Output(oa), Event::Output(ob)) => {
                assert!(a.is_consumed() && b.is_consumed());
                assert_eq!(oa._lease.bytes, 8 * pa.output_count() + q.output);
                assert_eq!(ob._lease.bytes, 8 * pb.output_count() + q.output);
                assert_eq!(frames[0].len(), pa.resources.frames_per_party);
                assert_eq!(frames[1].len(), pb.resources.frames_per_party);
                drop((a, b, ga, gb));
                for (role, output) in [&oa, &ob].into_iter().enumerate() {
                    let detached = frames[role].iter().map(|f| f._lease.bytes).sum::<usize>()
                        + output._lease.bytes;
                    assert_eq!(plans[role].lease.budget.used_bytes(),
                        plans[role].resources.plan_reservation_bytes + detached);
                }
                return ([oa, ob], frames, feed_count, advance_count);
            }
            _ => panic!("role schedules diverged"),
        };
    }
}

#[test]
fn reference_adapter_xor_edges_and_wider_b2a() {
    for (epoch, (k, signed, threshold, x)) in [
        (1, false, 0, 0), (1, false, 2, 1), (5, false, 7, 6), (5, false, 7, 7),
        (5, true, -16, -16), (5, true, 16, 15), (50, true, 0, -1),
        (50, true, 1i64 << 49, (1i64 << 49) - 1),
    ].into_iter().enumerate() {
        let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let wa = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let wb = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let dp = edge(&dealer, k, signed, threshold);
        let pa = edge(&wa, k, signed, threshold);
        let pb = edge(&wb, k, signed, threshold);
        assert_eq!(pa.material_steps().count(), 2);
        let xa = [3 & mask(k)];
        let xb = [(x as u64).wrapping_sub(xa[0]) & mask(k)];
        let base = context(epoch as u8 + 2);
        let a = pa.runtime(0, base, &xa).unwrap();
        let b = pb.runtime(1, base, &xb).unwrap();
        let (outputs, frames, _, _) = transported(&dp, &pa, &pb, base, false, a, b);
        let bit = u64::from(x < threshold);
        assert_eq!(outputs[0].shares()[0] ^ outputs[1].shares()[0], bit);
        assert_eq!(outputs[0].shares()[1].wrapping_add(outputs[1].shares()[1]) & mask(50), bit);
        for output in &outputs {
            assert!(output.shares()[0] <= 1);
            assert!(output.shares()[1] <= mask(50));
        }
        assert_eq!(1u64 ^ 1u64, 0); // observer only; never force native random shares
        drop((outputs, frames, dp, pa, pb));
        assert_eq!((dealer.used_bytes(), wa.used_bytes(), wb.used_bytes()), (0, 0, 0));
    }
}

#[test]
fn reference_adapter_mixed_packet_bytes_single_derivation() {
    for flip in [false, true] {
        let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let wa = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let wb = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let dp = mixed(&dealer);
        let pa = mixed(&wa).into_shared().unwrap();
        let pb = mixed(&wb).into_shared().unwrap();
        assert_eq!(pa.material_steps().count(), 5);
        let base = context(if flip { 4 } else { 3 });
        let (outputs, frames, feeds, advances) = if flip {
            // Closed supported owning carrier: ordinary metered Arc constructor.
            let a = pa.runtime_owned(0, base, &[3, 100]).unwrap();
            let b = pb.runtime_owned(1, base, &[3, 3996]).unwrap();
            transported(&dp, &pa, &pb, base, flip, a, b)
        } else {
            let a = pa.runtime(0, base, &[3, 100]).unwrap();
            let b = pb.runtime(1, base, &[3, 3996]).unwrap();
            transported(&dp, &pa, &pb, base, flip, a, b)
        };
        assert_eq!(feeds, 5);
        assert!(advances > 0);
        for (i, expected) in [1, 1, 17, 1, 3447].into_iter().enumerate() {
            let a = outputs[0].shares()[i];
            let b = outputs[1].shares()[i];
            assert_eq!(if pa.output_is_xor(i).unwrap() { a ^ b }
                else { a.wrapping_add(b) & mask(pa.output_bits(i).unwrap()) }, expected);
        }
        drop((outputs, frames, dp, pa, pb));
        assert_eq!((dealer.used_bytes(), wa.used_bytes(), wb.used_bytes()), (0, 0, 0));
    }
}

#[test]
fn reference_both_engine_emissions_and_retained_outputs() {
    let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let wa = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let wb = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let dp = mixed(&dealer);
    let pa = mixed(&wa);
    let pb = mixed(&wb);
    let a = pa.runtime(0, context(5), &[3, 100]).unwrap();
    let b = pb.runtime(1, context(5), &[3, 3996]).unwrap();
    let (outputs, mut frames, feeds, advances) = transported(&dp, &pa, &pb, context(5), true, a, b);
    assert!(feeds > 0 && advances > 0);
    assert_eq!(feeds + advances, pa.resources.frames_per_party);
    // All Engines already dropped; each detached owner remains independently live.
    for (role, budget) in [&wa, &wb].into_iter().enumerate() {
        while let Some(frame) = frames[role].pop() {
            assert!(!frame.as_bytes().is_empty());
            let bytes = frame._lease.bytes;
            let before = budget.used_bytes();
            drop(frame);
            assert_eq!(budget.used_bytes(), before - bytes);
        }
        assert_eq!(outputs[role].shares().len(), 5);
    }
    let [oa, ob] = outputs;
    let before = (wa.used_bytes(), wb.used_bytes());
    let bytes = (oa._lease.bytes, ob._lease.bytes);
    drop((oa, ob));
    assert_eq!((wa.used_bytes(), wb.used_bytes()), (before.0 - bytes.0, before.1 - bytes.1));
    drop((dp, pa, pb));
    assert_eq!((dealer.used_bytes(), wa.used_bytes(), wb.used_bytes()), (0, 0, 0));
}

#[test]
fn reference_cancel_and_attachment_failure_consume_without_refund_gap() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let p = mixed(&budget);
    let mut a = p.runtime(0, context(6), &[3, 100]).unwrap();
    let mut b = p.runtime(1, context(6), &[3, 3996]).unwrap();
    let mut events = (a.poll().unwrap(), b.poll().unwrap());
    let mut frames: [Vec<Frame<'_>>; 2] = [Vec::new(), Vec::new()];
    while frames[0].len() < 2 {
        events = match events {
            (Event::NeedMaterial { pc }, Event::NeedMaterial { pc: other }) => {
                assert_eq!(pc, other);
                let [ma, mb] = if matches!(p.instruction(pc).unwrap(), Instruction::ReferenceComparison(..)) {
                    issue_reference(&p, &request(context(6), pc, 0, [99; 32]), &budget).unwrap()
                } else { p.issue_step(pc, context(6)).unwrap() };
                (a.feed(ma).unwrap(), b.feed(mb).unwrap())
            }
            (Event::Frame(fa), Event::Frame(fb)) => {
                let next = (a.advance(fb.as_bytes()).unwrap(), b.advance(fa.as_bytes()).unwrap());
                frames[0].push(fa); frames[1].push(fb);
                next
            }
            _ => panic!("need two real frames"),
        };
    }
    drop(events);
    let remainder = (a.lease.bytes, b.lease.bytes);
    a.cancel(); b.cancel();
    assert!(a.is_consumed() && b.is_consumed());
    assert_eq!((a.lease.bytes, b.lease.bytes), remainder);
    let before = budget.used_bytes();
    drop((a, b));
    assert_eq!(budget.used_bytes(), before - remainder.0 - remainder.1);
    for frame in frames.iter().flatten() { assert!(!frame.as_bytes().is_empty()); }
    drop(frames);
    assert_eq!(budget.used_bytes(), p.resources.plan_reservation_bytes);

    // Reachable identity failure: legacy B2A issued on a genuinely different
    // Budget, matching plan/context/PC. Never forge an accepted active owner.
    let other = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut build = Builder::new([7; 32], b"reference-foreign-frame", &[5], &budget).unwrap();
    let legacy = build.lt_unsigned_xor(0, 7).unwrap();
    let reference = build.reference_comparison(0, false, 7).unwrap();
    let plan = build.finish(&[legacy.0, reference.0]).unwrap();
    let mut foreign_build = Builder::new([7; 32], b"reference-foreign-frame", &[5], &other).unwrap();
    let legacy = foreign_build.lt_unsigned_xor(0, 7).unwrap();
    let reference = foreign_build.reference_comparison(0, false, 7).unwrap();
    let foreign = foreign_build.finish(&[legacy.0, reference.0]).unwrap();
    assert_eq!(plan.digest(), foreign.digest());
    let mut engine = plan.runtime(0, context(7), &[3]).unwrap();
    assert!(matches!(engine.poll().unwrap(), Event::NeedMaterial { pc: 0 }));
    let [material, sibling] = foreign.issue_step(0, context(7)).unwrap();
    drop(sibling);
    let remainder = engine.lease.bytes;
    assert!(matches!(engine.feed(material), Err(Error::Context)));
    assert!(engine.is_consumed());
    assert!(engine.poll().is_err());
    assert_eq!(engine.lease.bytes, remainder);
    assert_eq!(other.used_bytes(), foreign.resources.plan_reservation_bytes);
    let before = budget.used_bytes();
    drop(engine);
    assert_eq!(budget.used_bytes(), before - remainder);
    drop((p, plan, foreign));
    assert_eq!((budget.used_bytes(), other.used_bytes()), (0, 0));
}
