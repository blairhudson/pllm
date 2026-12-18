use super::super::Event;
use super::*;
use zeroize::Zeroizing;

fn context() -> Context {
    Context {
        plan: [1; 32],
        session: [2; 32],
        operation: [3; 32],
        first_tensor_index: 7,
    }
}

fn bounded_transport_plan(budget: &Budget, bias: u64, old: bool) -> Plan<'_> {
    let mut b = Builder::new([18; 32], b"bounded-transport-control", &[50], budget).unwrap();
    // Nonzero PC exercises independent per-PC spec, not old atomic pc==0 path.
    let _ = b.constant(50, 0).unwrap();
    let row: Vec<_> = (0..1024u64).map(|i| bias + 17 * i).collect();
    let table = b.table(50, &row).unwrap();
    let out = if old { b.lookup(0, table) } else { b.bounded_table_lookup(0, table) }.unwrap();
    b.finish(&[out]).unwrap()
}

#[test]
fn bounded_lookup_actual_exported_material_is_strictly_below_old_four_chunks() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let old = bounded_transport_plan(&budget, 3, true);
    let new = bounded_transport_plan(&budget, 3, false);
    assert_eq!(old.resources.dcf_keys_per_party, 4);
    assert_eq!(new.resources.dcf_keys_per_party, 1);
    let [oa, ob] = old.issue_step(1, context()).unwrap();
    let [na, nb] = new.issue_step(1, context()).unwrap();
    let old_packets = [oa.export_packet().unwrap(), ob.export_packet().unwrap()];
    let new_packets = [na.export_packet().unwrap(), nb.export_packet().unwrap()];
    for role in 0..2 {
        let old_bytes = old_packets[role].as_bytes().len();
        let new_bytes = new_packets[role].as_bytes().len();
        assert!(new_bytes < old_bytes);
        // Native codec layouts: envelope120 + mask8 + (root24 + 10*26),
        // versus envelope120 + four*(root24 + 50*26 + 24).
        assert_eq!(new_bytes, 412);
        assert_eq!(old_bytes, 5512);
        assert_eq!(new_bytes, new.step_transport_resources(1).unwrap().packet_bytes_bound);
        assert_eq!(old_bytes, old.step_transport_resources(1).unwrap().packet_bytes_bound);
    }
    assert!(new.one_hot_spec(1).is_err());
    drop((old_packets, new_packets, old, new));
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn bounded_lookup_cross_table_lane_request_replay_and_failed_import_burn() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let plan = bounded_transport_plan(&budget, 3, false).repeat_tensor(2).unwrap();
    let other = bounded_transport_plan(&budget, 4, false).repeat_tensor(2).unwrap();
    let mut guard = ImportGuard::new(16, &budget).unwrap();
    let [first, first_other] = plan.issue_step(1, context()).unwrap();
    let [fresh, fresh_other] = plan.issue_step(1, context()).unwrap();
    let first = first.export_packet().unwrap();
    let fresh = fresh.export_packet().unwrap();
    assert_ne!(first.nonce(), fresh.nonce());
    assert_ne!(first.as_bytes(), fresh.as_bytes());
    drop((first, fresh, first_other, fresh_other));
    // Different table, virtual lane PC, session, operation and tensor request.
    for kind in 0..5 {
        let [a, b] = plan.issue_step(1, context()).unwrap();
        drop(b);
        let packet = a.export_packet().unwrap();
        let nonce = packet.nonce();
        let mut wrong_context = context();
        if kind == 2 { wrong_context.session[0] ^= 1; }
        if kind == 3 { wrong_context.operation[0] ^= 1; }
        if kind == 4 { wrong_context.first_tensor_index += 1; }
        let target = if kind == 0 { &other } else { &plan };
        let pc = if kind == 1 { 3 } else { 1 };
        assert!(target.import_step_bytes(pc, wrong_context, 0, nonce,
            packet.as_bytes(), &mut guard).is_err());
        // Even valid original packet/context cannot retry a failed claim.
        assert!(plan.import_step_bytes(1, context(), 0, nonce,
            packet.as_bytes(), &mut guard).is_err());
    }
    let [a, b] = plan.issue_step(1, context()).unwrap();
    drop(b);
    let packet = a.export_packet().unwrap();
    let nonce = packet.nonce();
    let material = plan.import_step_bytes(1, context(), 0, nonce,
        packet.as_bytes(), &mut guard).unwrap();
    assert!(plan.import_step_bytes(1, context(), 0, nonce,
        packet.as_bytes(), &mut guard).is_err());
    let mut runtime = other.runtime(0, context(), &[0, 0]).unwrap();
    assert!(matches!(runtime.poll().unwrap(), Event::NeedMaterial { pc: 1 }));
    assert!(runtime.feed(material).is_err());
    assert!(runtime.is_consumed());
    assert!(runtime.poll().is_err());
    drop(runtime); drop((packet, guard)); drop((plan, other));
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn bounded_lookup_import_retains_cached_or_local_originals_through_contraction() {
    use super::super::{PrimitiveEvent, Primitive};
    for cached in [false, true] {
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let cache = cache::SourceTableCache::new([92; 32], cache::Limits {
            max_entries: 1, max_retained_bytes: MAX_PLAN_BYTES,
        }, &budget).unwrap();
        let bounds = gates::InputRange { min: -65, max: 65 };
        let plan = if cached { gates::silu_cached(bounds, &cache) }
            else { gates::silu(bounds, &budget) }.unwrap().0;
        let pc = plan.material_steps().find(|&pc|
            matches!(plan.instruction(pc).unwrap(), Instruction::BoundedTableLookup(..))).unwrap();
        let instruction = plan.instruction(pc).unwrap();
        let [a, b] = plan.issue_step(pc, context()).unwrap();
        let pa = a.export_packet().unwrap();
        let pb = b.export_packet().unwrap();
        let mut guard = ImportGuard::new(2, &budget).unwrap();
        let a = plan.import_step_bytes(pc, context(), 0, pa.nonce(), pa.as_bytes(), &mut guard).unwrap();
        let b = plan.import_step_bytes(pc, context(), 1, pb.nonce(), pb.as_bytes(), &mut guard).unwrap();
        assert!(matches!(&a.primitive, Primitive::BoundedLookup(_)));
        drop((pa, pb, plan, cache));
        let (mut a, mut b) = (a.primitive, b.primitive);
        let fa = a.start(instruction, &[mask(50) - 19, 0, 0]).unwrap();
        let fb = b.start(instruction, &[1u64.wrapping_sub(mask(50) - 19) & mask(50), 0, 0]).unwrap();
        let PrimitiveEvent::Scalar(x) = a.advance(fb.as_bytes()).unwrap() else { panic!("scalar") };
        let PrimitiveEvent::Scalar(y) = b.advance(fa.as_bytes()).unwrap() else { panic!("scalar") };
        assert_eq!(x.wrapping_add(*y) & mask(50), 31); // Frozen T[1].
        assert!(a.advance(fb.as_bytes()).is_err());
        drop((a, b, fa, fb, x, y, guard));
        assert_eq!(budget.used_bytes(), 0);
    }
}

#[test]
fn mixed_width_lookup_plan_transport_roundtrip_and_last_plan_drop() {
    let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    fn make(budget: &Budget) -> Plan<'_> {
        let mut b = Builder::new([7; 32], b"neutral-mixed-transport", &[10], budget).unwrap();
        let t = b.table_mixed(10, 50, &[17, (1u64 << 50) - 1]).unwrap();
        let o = b.lookup(0, t).unwrap();
        b.finish(&[o]).unwrap()
    }
    let dp = make(&dealer);
    let wp = make(&worker);
    assert_eq!(dp.digest(), wp.digest());
    let pc = dp.material_steps().next().unwrap();
    let [a, b] = dp.issue_step(pc, context()).unwrap();
    let pa = a.export_packet().unwrap();
    let pb = b.export_packet().unwrap();
    let mut guard = ImportGuard::new(2, &worker).unwrap();
    let a = wp.import_step_bytes(pc, context(), 0, pa.nonce(), pa.as_bytes(), &mut guard).unwrap();
    let b = wp.import_step_bytes(pc, context(), 1, pb.nonce(), pb.as_bytes(), &mut guard).unwrap();
    drop((pa, pb, dp));
    assert_eq!(dealer.used_bytes(), 0);
    let mut ra = wp.runtime(0, context(), &[1023]).unwrap();
    let mut rb = wp.runtime(1, context(), &[2]).unwrap();
    assert!(matches!(ra.poll().unwrap(), Event::NeedMaterial { .. }));
    assert!(matches!(rb.poll().unwrap(), Event::NeedMaterial { .. }));
    let Event::Frame(fa) = ra.feed(a).unwrap() else { panic!("frame") };
    let Event::Frame(fb) = rb.feed(b).unwrap() else { panic!("frame") };
    let Event::Output(oa) = ra.advance(fb.as_bytes()).unwrap() else { panic!("output") };
    let Event::Output(ob) = rb.advance(fa.as_bytes()).unwrap() else { panic!("output") };
    assert_eq!((oa.shares()[0] + ob.shares()[0]) & ((1u64 << 50) - 1), (1u64 << 50) - 1);
    drop((ra, rb)); drop((fa, fb, oa, ob, guard)); drop(wp);
    assert_eq!(worker.used_bytes(), 0);
}
fn mixed_plan(budget: &Budget) -> Plan<'_> {
    let mut b = Builder::new([8; 32], b"wire-mixed-plan", &[5, 5, 50], budget).unwrap();
    let product = b.multiply(0, 1).unwrap();
    let bit = b.lt_unsigned(0, 9).unwrap();
    let selected = b.select(bit, product, 1).unwrap();
    let table = b.table(5, &[10, 11, 12, 13, 14, 15, 16, 17]).unwrap();
    let lookup = b.lookup(1, table).unwrap();
    let tr = b
        .convert(
            0,
            conversions::Operation::Tr {
                shift: 2,
                range: conversions::SignedRange::full_ring(5).unwrap(),
            },
            3,
        )
        .unwrap();
    let ars = b
        .convert(
            0,
            conversions::Operation::Ars {
                shift: 1,
                range: conversions::SignedRange::full_ring(5).unwrap(),
            },
            5,
        )
        .unwrap();
    let zero = b.convert(1, conversions::Operation::ZeroExtend, 9).unwrap();
    let signed = b
        .convert(
            0,
            conversions::Operation::SignExtend {
                range: conversions::SignedRange::full_ring(5).unwrap(),
            },
            9,
        )
        .unwrap();
    let gelu = b.gelu(2).unwrap();
    b.finish(&[product, bit, selected, lookup, tr, ars, zero, signed, gelu])
        .unwrap()
}
fn small_plan<'a>(budget: &'a Budget, contract: &[u8]) -> Plan<'a> {
    let mut b = Builder::new([8; 32], contract, &[5, 5], budget).unwrap();
    let product = b.multiply(0, 1).unwrap();
    let other = b
        .convert(
            0,
            conversions::Operation::Ars {
                shift: 1,
                range: conversions::SignedRange::full_ring(5).unwrap(),
            },
            5,
        )
        .unwrap();
    let local = b.constant(5, 1).unwrap();
    let table = b.table(5, &[10, 11, 12, 13]).unwrap();
    let lookup = b.lookup(1, table).unwrap();
    b.finish(&[product, other, local, lookup]).unwrap()
}

#[test]
fn separate_dealer_and_workers_compute_all_material_kinds_from_real_bytes() {
    let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let left = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let right = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let dp = mixed_plan(&dealer);
    let lp = mixed_plan(&left);
    let rp = mixed_plan(&right);
    assert_eq!(dp.digest(), lp.digest());
    assert_eq!(dp.digest(), rp.digest());
    let lr = lp.transport_resources(1, 32).unwrap();
    let rr = rp.transport_resources(1, 32).unwrap();
    let mut lg = ImportGuard::new(32, &left).unwrap();
    let mut rg = ImportGuard::new(32, &right).unwrap();
    let mut a = lp.runtime(0, context(), &[0, 0, 0]).unwrap();
    let mut b = rp.runtime(1, context(), &[7, 3, 4096]).unwrap();
    let mut ea = a.poll().unwrap();
    let mut eb = b.poll().unwrap();
    let mut steps = 0;
    let mut kinds = [false; 4];
    loop {
        match (ea, eb) {
            (Event::NeedMaterial { pc: pa }, Event::NeedMaterial { pc: pb }) => {
                assert_eq!(pa, pb);
                let pc = pa;
                let [ma, mb] = dp.issue_step(pc, context()).unwrap();
                let pa = ma.export_packet().unwrap();
                let pb = mb.export_packet().unwrap();
                let nonce = pa.nonce();
                let bound = dp.step_transport_resources(pc).unwrap();
                assert!(pa.as_bytes().len() <= bound.packet_bytes_bound);
                assert!(pb.as_bytes().len() <= bound.packet_bytes_bound);
                kinds[match pa.as_bytes()[8] {
                    1 => 0,
                    2 => 1,
                    3 => 2,
                    4 => 3,
                    _ => panic!("namespace"),
                }] = true;
                let ba = Zeroizing::new(pa.as_bytes().to_vec());
                let bb = Zeroizing::new(pb.as_bytes().to_vec());
                drop((pa, pb)); // Dealer parties and packet owners gone before worker import.
                assert_eq!(dealer.used_bytes(), dp.resources.plan_reservation_bytes);
                let ma = lp
                    .import_step_bytes(pc, context(), 0, nonce, &ba, &mut lg)
                    .unwrap();
                let mb = rp
                    .import_step_bytes(pc, context(), 1, nonce, &bb, &mut rg)
                    .unwrap();
                ea = a.feed(ma).unwrap();
                eb = b.feed(mb).unwrap();
                steps += 1;
            }
            (Event::Frame(fa), Event::Frame(fb)) => {
                ea = a.advance(fb.as_bytes()).unwrap();
                eb = b.advance(fa.as_bytes()).unwrap();
            }
            (Event::Output(oa), Event::Output(ob)) => {
                let expected = [21, 1, 21, 13, 1, 3, 3, 7, 3447];
                for (i, expected) in expected.into_iter().enumerate() {
                    assert_eq!(
                        oa.shares()[i].wrapping_add(ob.shares()[i])
                            & mask(lp.output_bits(i).unwrap()),
                        expected
                    );
                }
                break;
            }
            _ => panic!("public schedules diverged"),
        }
        assert!(left.used_bytes() <= lr.combined_worker_reservation_bytes);
        assert!(right.used_bytes() <= rr.combined_worker_reservation_bytes);
    }
    assert_eq!(steps, dp.resources.secret_steps);
    assert!(kinds.into_iter().all(|present| present));
    drop((a, b, lg, rg));
    drop((dp, lp, rp));
    assert_eq!(dealer.used_bytes(), 0);
    assert_eq!(left.used_bytes(), 0);
    assert_eq!(right.used_bytes(), 0);
}

#[test]
fn checked_rms_material_payload_matches_quote() {
    use super::super::wire::ENVELOPE_BYTES;
    use super::cache::{Limits, SourceTableCache};

    fn predicate_body(body: &[u8], bits: u8, shape: crate::fusefss::Shape) -> Result<(usize, usize, usize), Error> {
        use crate::fusefss_backend::wire::Reader;
        use crate::{compact_dcf::RingComparison, fusefss::Opcode, shared_wide_product::ring};
        let mut input = Reader::new(body);
        let _mask = Zeroizing::new(input.word(bits)?);
        let mut private = 8usize;
        let mut public = 0usize;
        for _ in 0..shape.queries {
            let query_bits = u8::try_from(input.word(6)?).map_err(|_| Error::Context)?;
            if query_bits == 0 || query_bits > bits { return Err(Error::Context); }
            let _shift = input.word(query_bits)?;
            // Canonical encoded DCF key, not its resource quote or capacity.
            let len = 24usize.checked_add(26usize.checked_mul(usize::from(query_bits)).ok_or(Error::Context)?).ok_or(Error::Context)?;
            RingComparison::validate_material(input.take(len)?, query_bits, 1)?;
            private = private.checked_add(len).ok_or(Error::Context)?;
            public = public.checked_add(16).ok_or(Error::Context)?;
        }
        let mut bit_count = 0;
        let mut gates = 0;
        let mut count = 0;
        for output in 0..shape.boolean_outputs {
            let mut depth = 0usize;
            for _ in 0..shape.program_lengths[output] {
                let op = input.word(3)?;
                let arg = Zeroizing::new(input.word(32)?);
                if op == Opcode::Bit as u64 && *arg <= 1 {
                    depth += 1;
                    bit_count += 1;
                    private = private.checked_add(8).ok_or(Error::Context)?;
                    public = public.checked_add(8).ok_or(Error::Context)?;
                } else {
                    public = public.checked_add(16).ok_or(Error::Context)?;
                    if op == Opcode::Query as u64 && *arg < shape.queries as u64 {
                        depth += 1;
                    } else if op == Opcode::Not as u64 && *arg == 0 && depth >= 1 {
                    } else if [Opcode::Xor as u64, Opcode::And as u64, Opcode::Or as u64].contains(&op) && *arg == 0 && depth >= 2 {
                        depth -= 1;
                        gates += usize::from(op == Opcode::And as u64 || op == Opcode::Or as u64);
                    } else { return Err(Error::Context); }
                }
                count += 1;
                if count > shape.vm_ops { return Err(Error::Context); }
            }
            if depth != 1 { return Err(Error::Context); }
        }
        if count != shape.vm_ops || gates != shape.boolean_ands { return Err(Error::Context); }
        for _ in 0..shape.boolean_ands {
            let _triple = ring::TripleShare::read_material(&mut input, 1)?;
            private = private.checked_add(ring::TRIPLE_BYTES).ok_or(Error::Context)?;
        }
        input.finish()?;
        Ok((private, public, bit_count))
    }

    fn execute(
        plans: [&Plan<'_>; 3], ctx: Context, inputs: [&[u64]; 2],
    ) -> ([Vec<u64>; 2], [usize; 2]) {
        let [dp, lp, rp] = plans;
        assert_eq!(dp.digest(), lp.digest());
        assert_eq!(dp.digest(), rp.digest());
        let mut lg = ImportGuard::new_indexed(dp.resources().secret_steps, lp.lease.budget).unwrap();
        let mut rg = ImportGuard::new_indexed(dp.resources().secret_steps, rp.lease.budget).unwrap();
        let mut a = lp.runtime(0, ctx, inputs[0]).unwrap();
        let mut b = rp.runtime(1, ctx, inputs[1]).unwrap();
        let mut ea = a.poll().unwrap();
        let mut eb = b.poll().unwrap();
        let mut payload = [0usize; 2];
        let mut steps = 0;
        let mut predicates = 0;
        let mut conversions = 0;
        let mut selects = 0;
        loop {
            match (ea, eb) {
                (Event::NeedMaterial { pc: pa }, Event::NeedMaterial { pc: pb }) => {
                    assert_eq!(pa, pb);
                    let [ma, mb] = dp.issue_step(pa, ctx).unwrap();
                    let pa_bytes = ma.export_packet().unwrap();
                    let pb_bytes = mb.export_packet().unwrap();
                    assert_eq!(pa_bytes.nonce(), pb_bytes.nonce());
                    assert_eq!(pa_bytes.as_bytes()[9], 0);
                    assert_eq!(pb_bytes.as_bytes()[9], 1);
                    let instruction = dp.instruction(pa).unwrap();
                    let descriptor = match instruction {
                        Instruction::Predicate(value, signed, threshold) => {
                            predicates += 1;
                            Some(crate::fusefss::Descriptor::simple_comparison(dp.register(value).unwrap().bits, signed, threshold).unwrap())
                        }
                        Instruction::Convert(..) => { conversions += 1; None }
                        Instruction::Select(..) => { selects += 1; None }
                        _ => None,
                    };
                    for (role, packet) in [pa_bytes.as_bytes(), pb_bytes.as_bytes()].into_iter().enumerate() {
                        let end = packet.len().checked_sub(ENVELOPE_BYTES - crate::material_wire::HEADER).unwrap();
                        let body = &packet[crate::material_wire::HEADER..end];
                        let (private, public) = if let Some(descriptor) = &descriptor {
                            let shape = descriptor.shape();
                            let bits = descriptor.word().bits;
                            let (private, public, bit_count) = predicate_body(body, bits, shape).unwrap();
                            let encoded = private - 8 * (1 + bit_count)
                                - shape.boolean_ands * crate::shared_wide_product::ring::TRIPLE_BYTES;
                            assert_eq!(dp.step_transport_and_key_bytes(pa).unwrap().1, encoded);
                            if ctx.operation[..4] == [1, 4, 0, 0] {
                                assert_eq!((shape.queries, shape.vm_ops, bit_count, shape.boolean_ands), (2, 9, 3, 1));
                            }
                            assert!(predicate_body(&body[..body.len() - 1], bits, shape).is_err());
                            let mut trailing = Zeroizing::new(body.to_vec());
                            trailing.push(0);
                            assert!(predicate_body(&trailing, bits, shape).is_err());
                            let mut malformed = Zeroizing::new(body.to_vec());
                            malformed[8..16].copy_from_slice(&0u64.to_le_bytes());
                            assert!(predicate_body(&malformed, bits, shape).is_err());
                            (private, public)
                        } else { (body.len(), 0) };
                        assert_eq!(packet.len(), ENVELOPE_BYTES + private + public);
                        payload[role] += private;
                    }
                    let ma = lp.import_step_bytes(pa, ctx, 0, pa_bytes.nonce(), pa_bytes.as_bytes(), &mut lg).unwrap();
                    let mb = rp.import_step_bytes(pb, ctx, 1, pb_bytes.nonce(), pb_bytes.as_bytes(), &mut rg).unwrap();
                    ea = a.feed(ma).unwrap();
                    eb = b.feed(mb).unwrap();
                    steps += 1;
                }
                (Event::Frame(fa), Event::Frame(fb)) => {
                    ea = a.advance(fb.as_bytes()).unwrap();
                    eb = b.advance(fa.as_bytes()).unwrap();
                }
                (Event::Output(oa), Event::Output(ob)) => {
                    assert_eq!(steps, dp.resources.secret_steps);
                    if ctx.operation[..4] == [1, 4, 0, 0] {
                        assert_eq!((steps, predicates, conversions, selects), (28, 8, 8, 12));
                    }
                    let quoted = dp.resources.private_material_bytes_total;
                    assert_eq!(payload[0] + payload[1], quoted);
                    assert_eq!(payload[0], quoted / 2);
                    assert_eq!(payload[1], quoted / 2);
                    return ([oa.shares().to_vec(), ob.shares().to_vec()], payload);
                }
                _ => panic!("public schedules diverged"),
            }
        }
    }

    for rows in [1usize, 2] {
        for width in [4usize, 8] {
            let budgets = std::array::from_fn::<_, 3, _>(|_| Budget::new(MAX_ALLOCATION_BYTES).unwrap());
            let caches = budgets.each_ref().map(|budget| SourceTableCache::new(
                [7; 32], Limits { max_entries: 2, max_retained_bytes: 1024 * 1024 }, budget,
            ).unwrap());
            let gamma = vec![4096; width];
            let beta = vec![0; width];
            let range = kernels::InputRange { min: -4096, max: 4096 };
            let binding = kernels::Binding { source_digest: [5; 32], contract_digest: [6; 32] };
            let mut validity = [vec![0], vec![1]];
            let mut total = [0usize; 2];
            let mut quoted_total = 0;
            for row in 0..rows {
                let mut ctx = context();
                ctx.operation[..4].copy_from_slice(&[rows as u8, width as u8, row as u8, 0]);
                let input: Vec<_> = (0..width).map(|i| {
                    (if (i + row) % 2 == 0 { -4096i64 } else { 4096 }) as u64 & mask(50)
                }).collect();
                let zero = vec![0; width];
                let plans = budgets.each_ref().map(|budget| kernels::checked_range_with_fallback(
                    binding, &vec![range; width], range, kernels::RangeFallback::WholeRow, budget,
                ).unwrap().0);
                quoted_total += plans[0].resources.private_material_bytes_total;
                let (guarded, bytes) = execute(plans.each_ref(), ctx, [&zero, &input]);
                for role in 0..2 { total[role] += bytes[role]; }
                drop(plans);
                let pairs = [vec![validity[0][0], guarded[0][width]], vec![validity[1][0], guarded[1][width]]];
                ctx.operation[3] = 1;
                let plans = budgets.each_ref().map(|budget| kernels::validity_and(binding, budget).unwrap().0);
                quoted_total += plans[0].resources.private_material_bytes_total;
                let (combined, bytes) = execute(plans.each_ref(), ctx, [&pairs[0], &pairs[1]]);
                validity = combined;
                for role in 0..2 { total[role] += bytes[role]; }
                drop(plans);
                ctx.operation[3] = 2;
                let spec = norm::Spec { kind: norm::Kind::Rms, input_min: -4096, input_max: 4096, gamma: &gamma, beta: &beta };
                let energy = u128::try_from(width).unwrap().checked_mul(4096u128.pow(2)).unwrap();
                let plans = caches.each_ref().map(|cache| norm::compile_cached_with_row_energy([5; 32], &spec, energy, cache).unwrap());
                for plan in &plans {
                    assert_eq!(plan.code.iter().filter(|op| matches!(op, Instruction::Lookup(..))).count(), 1);
                }
                quoted_total += plans[0].resources.private_material_bytes_total;
                let (output, bytes) = execute(plans.each_ref(), ctx, [&guarded[0][..width], &guarded[1][..width]]);
                for role in 0..2 { total[role] += bytes[role]; }
                let s = u128::from(energy) + 1;
                let exponent = 127 - s.leading_zeros();
                let mantissa = (128 * s >> exponent) - 128;
                let reciprocal = (( (1u128 << 55) * width as u128) / ((128 + mantissa) << exponent)).isqrt() as i128;
                for i in 0..width {
                    let x = if (i + row) % 2 == 0 { -4096i128 } else { 4096 };
                    let expected = ((((x * reciprocal) >> 12) * 4096) >> 12) as u64 & mask(50);
                    assert_eq!(output[0][i].wrapping_add(output[1][i]) & mask(50), expected);
                }
                assert_eq!(validity[0][0].wrapping_add(validity[1][0]) & mask(50), 1);
            }
            assert_eq!(total[0] + total[1], quoted_total);
            assert_eq!(total[0], quoted_total / 2);
            assert_eq!(total[1], quoted_total / 2);
            for cache in &caches { assert_eq!(cache.stats().table_constructions, 1); }
            drop(caches);
            for budget in &budgets { assert_eq!(budget.used_bytes(), 0); }
        }
    }
}

#[test]
fn substitutions_and_bad_public_steps_burn_session_claims() {
    let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let dp = small_plan(&dealer, b"same");
    let wp = small_plan(&worker, b"same");
    let foreign = small_plan(&worker, b"foreign");
    for case in 0..9 {
        let [ma, mb] = dp.issue_step(0, context()).unwrap();
        drop(mb);
        let packet = ma.export_packet().unwrap();
        let nonce = packet.nonce();
        let mut bytes = Zeroizing::new(packet.as_bytes().to_vec());
        let mut ctx = context();
        let mut role = 0;
        let mut pc = 0;
        let mut expected_nonce = nonce;
        let mut plan = &wp;
        match case {
            0 => ctx.operation[0] ^= 1,
            1 => role = 1,
            2 => pc = 1, // Different conversion operation, same input/output ring.
            3 => pc = 3, // Different material kind: public lookup.
            4 => plan = &foreign,
            5 => bytes[88] ^= 1,
            6 => expected_nonce[0] ^= 1,
            7 => pc = 2, // Local-only public instruction.
            _ => pc = usize::MAX,
        }
        let mut guard = ImportGuard::new(2, &worker).unwrap();
        assert!(plan
            .import_step_bytes(pc, ctx, role, expected_nonce, &bytes, &mut guard)
            .is_err());
        assert!(matches!(
            plan.import_step_bytes(pc, ctx, role, expected_nonce, &bytes, &mut guard),
            Err(Error::Consumed)
        ));
    }
}

#[test]
fn packet_outlives_dealer_plan_and_replay_survives_cancel() {
    let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let material = {
        let plan = small_plan(&dealer, b"same");
        let [a, b] = plan.issue_step(0, context()).unwrap();
        drop(b);
        a
    };
    let packet = material.export_packet().unwrap();
    assert_eq!(dealer.used_bytes(), packet.as_bytes().len());
    let plan = small_plan(&worker, b"same");
    let mut guard = ImportGuard::new(2, &worker).unwrap();
    let nonce = packet.nonce();
    let mut runtime = plan.runtime(0, context(), &[0, 0]).unwrap();
    assert!(matches!(
        runtime.poll().unwrap(),
        Event::NeedMaterial { pc: 0 }
    ));
    let material = plan
        .import_step_bytes(0, context(), 0, nonce, packet.as_bytes(), &mut guard)
        .unwrap();
    let frame = match runtime.feed(material).unwrap() {
        Event::Frame(f) => f,
        _ => panic!("opening"),
    };
    runtime.cancel();
    assert!(runtime.is_consumed());
    assert!(matches!(
        plan.import_step_bytes(0, context(), 0, nonce, packet.as_bytes(), &mut guard),
        Err(Error::Consumed)
    ));
    drop(runtime);
    drop(guard);
    assert_eq!(
        worker.used_bytes(),
        plan.resources.plan_reservation_bytes + frame.as_bytes().len()
    );
    drop(frame);
    drop(plan);
    drop(packet);
    assert_eq!(worker.used_bytes(), 0);
    assert_eq!(dealer.used_bytes(), 0);
}

#[test]
fn packet_capacity_and_all_import_allocation_failpoints_are_bounded() {
    let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let dp = small_plan(&dealer, b"same");
    let wp = small_plan(&worker, b"same");
    let [ma, mb] = dp.issue_step(0, context()).unwrap();
    drop(mb);
    let packet = ma.export_packet().unwrap();
    let nonce = packet.nonce();
    let r = wp.step_transport_resources(0).unwrap();
    assert_eq!(packet.as_bytes().len(), r.packet_bytes_bound);
    let oversized = vec![0; r.packet_bytes_bound + 1];
    let mut guard = ImportGuard::new(1, &worker).unwrap();
    worker
        .fail_after
        .store(0, std::sync::atomic::Ordering::SeqCst);
    assert!(matches!(
        wp.import_step_bytes(0, context(), 0, nonce, &oversized, &mut guard),
        Err(Error::Resource)
    ));
    worker
        .fail_after
        .store(-1, std::sync::atomic::Ordering::SeqCst);
    drop(guard);
    let baseline = worker.used_bytes();
    let mut succeeded = false;
    for fail in 0..8 {
        let mut guard = ImportGuard::new(1, &worker).unwrap();
        worker
            .fail_after
            .store(fail, std::sync::atomic::Ordering::SeqCst);
        let result = wp.import_step_bytes(0, context(), 0, nonce, packet.as_bytes(), &mut guard);
        worker
            .fail_after
            .store(-1, std::sync::atomic::Ordering::SeqCst);
        match result {
            Ok(material) => {
                drop(material);
                succeeded = true;
            }
            Err(Error::Allocation) => {}
            Err(e) => panic!("unexpected {e:?}"),
        }
        assert!(matches!(
            wp.import_step_bytes(0, context(), 0, nonce, packet.as_bytes(), &mut guard),
            Err(Error::Consumed)
        ));
        drop(guard);
        assert_eq!(worker.used_bytes(), baseline);
        if succeeded {
            break;
        }
    }
    assert!(succeeded);
}

#[test]
fn optional_pricing_preserves_historical_resources_and_plan_digest() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let plan = mixed_plan(&budget);
    let before = plan.resources();
    let digest = plan.digest();
    let resident = budget.used_bytes();
    let base = plan.transport_resources(0, 32).unwrap();
    let retained = plan.transport_resources(3, 32).unwrap();
    assert_eq!(
        retained.retained_packet_bytes,
        3 * base.largest_packet_bytes_bound
    );
    assert_eq!(
        retained.combined_worker_reservation_bytes,
        base.combined_worker_reservation_bytes + retained.retained_packet_bytes
    );
    assert_eq!(retained.guard_reservation_bytes, 32 * 33);
    assert_eq!(plan.digest(), digest);
    assert_eq!(
        plan.resources().combined_reservation_bytes,
        before.combined_reservation_bytes
    );
    assert_eq!(
        plan.resources().private_material_bytes_total,
        before.private_material_bytes_total
    );
    assert_eq!(budget.used_bytes(), resident);
    assert!(matches!(
        plan.transport_resources(usize::MAX, 32),
        Err(Error::Resource)
    ));
    assert!(matches!(
        plan.transport_resources(0, 4097),
        Err(Error::Resource)
    ));
}

#[test]
fn all_native_kinds_import_failpoints_retire_descriptors_packets_and_material() {
    let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let dp = mixed_plan(&dealer);
    let wp = mixed_plan(&worker);
    for (pc, instruction) in dp.code.iter().enumerate() {
        if matches!(
            instruction,
            Instruction::Constant(_)
                | Instruction::Add(..)
                | Instruction::Sub(..)
                | Instruction::PublicMultiply(..)
                | Instruction::Narrow(_)
        ) {
            continue;
        }
        let [a, b] = dp.issue_step(pc, context()).unwrap();
        drop(b);
        let packet = a.export_packet().unwrap();
        let nonce = packet.nonce();
        let baseline = worker.used_bytes();
        let mut completed = false;
        for fail in 0..40 {
            // Each iteration models an independent receiving session for this
            // allocation test only, never a retry with a reset live guard.
            let mut guard = ImportGuard::new(1, &worker).unwrap();
            worker
                .fail_after
                .store(fail, std::sync::atomic::Ordering::SeqCst);
            let result =
                wp.import_step_bytes(pc, context(), 0, nonce, packet.as_bytes(), &mut guard);
            worker
                .fail_after
                .store(-1, std::sync::atomic::Ordering::SeqCst);
            match result {
                Ok(material) => {
                    drop(material);
                    completed = true;
                }
                Err(Error::Allocation) => {}
                Err(error) => panic!("pc {pc} fail {fail}: {error:?}"),
            }
            assert!(matches!(
                wp.import_step_bytes(pc, context(), 0, nonce, packet.as_bytes(), &mut guard),
                Err(Error::Consumed)
            ));
            drop(guard);
            assert_eq!(worker.used_bytes(), baseline, "pc {pc}, allocation {fail}");
            if completed {
                break;
            }
        }
        assert!(completed, "all allocations reached at pc {pc}");
        assert_eq!(
            dealer.used_bytes(),
            dp.resources.plan_reservation_bytes + packet.as_bytes().len()
        );
    }
}

#[test]
fn failed_import_feed_result_burns_waiting_runtime() {
    let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let dp = small_plan(&dealer, b"same");
    let wp = small_plan(&worker, b"same");
    let [a, b] = dp.issue_step(0, context()).unwrap();
    drop(b);
    let packet = a.export_packet().unwrap();
    let mut guard = ImportGuard::new(1, &worker).unwrap();
    let mut runtime = wp.runtime(0, context(), &[1, 2]).unwrap();
    assert!(matches!(
        runtime.poll().unwrap(),
        Event::NeedMaterial { pc: 0 }
    ));
    let mut foreign = context();
    foreign.session[0] ^= 1;
    let result = wp.import_step_bytes(0, foreign, 0, packet.nonce(), packet.as_bytes(), &mut guard);
    assert!(matches!(runtime.feed_result(result), Err(Error::Context)));
    assert!(runtime.is_consumed());
}

#[test]
fn retained_receiver_packet_and_frame_owners_outlive_cancelled_plan() {
    let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let dp = small_plan(&dealer, b"same");
    let wp = small_plan(&worker, b"same");
    let pricing = wp.transport_resources(1, 2).unwrap();
    let [a, b] = dp.issue_step(0, context()).unwrap();
    drop(b);
    let source = a.export_packet().unwrap();
    let packet = MaterialPacket::from_bytes(source.as_bytes(), &worker).unwrap();
    let delivered = MaterialPacket::from_bytes(source.as_bytes(), &worker).unwrap();
    drop(source);
    let mut guard = ImportGuard::new(2, &worker).unwrap();
    let material = wp
        .import_step(0, context(), 0, packet.nonce(), delivered, &mut guard)
        .unwrap();
    let mut runtime = wp.runtime(0, context(), &[0, 0]).unwrap();
    assert!(matches!(
        runtime.poll().unwrap(),
        Event::NeedMaterial { pc: 0 }
    ));
    let frame = match runtime.feed(material).unwrap() {
        Event::Frame(frame) => frame,
        _ => panic!("opening"),
    };
    assert!(worker.used_bytes() <= pricing.combined_worker_reservation_bytes);
    runtime.cancel();
    drop(runtime);
    drop(wp);
    drop(guard);
    assert_eq!(
        worker.used_bytes(),
        packet.as_bytes().len() + frame.as_bytes().len()
    );
    drop(packet);
    drop(frame);
    assert_eq!(worker.used_bytes(), 0);
}

#[test]
fn request_layout_pricing_charges_full_guard_without_changing_other_owners() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let plan = mixed_plan(&budget);
    let digest = plan.digest();
    let historical = plan.resources();
    let baseline = budget.used_bytes();
    let legacy = plan.transport_resources(1, 32).unwrap();
    assert_eq!(
        legacy,
        plan.transport_resources_with_guard(1, ImportGuardLayout::legacy(32).unwrap())
            .unwrap()
    );
    let layout = ImportGuardLayout::for_requests(49_933).unwrap();
    let priced = plan
        .transport_resources_indexed(1, layout.capacity())
        .unwrap();
    assert_eq!(
        priced,
        plan.transport_resources_with_guard(1, layout).unwrap()
    );
    assert_eq!(
        priced.guard_reservation_bytes,
        ImportGuard::indexed_reservation_bytes(layout.capacity()).unwrap()
    );
    assert_eq!(priced.guard_reservation_bytes, layout.reservation_bytes());
    assert!(priced.guard_reservation_bytes > 4096 * 33);
    assert_eq!(
        priced.combined_worker_reservation_bytes,
        legacy.combined_worker_reservation_bytes - legacy.guard_reservation_bytes
            + layout.reservation_bytes()
    );
    assert_eq!(
        priced.combined_dealer_export_reservation_bytes,
        legacy.combined_dealer_export_reservation_bytes
    );
    assert_eq!(
        priced.retained_frame_bytes_per_party,
        legacy.retained_frame_bytes_per_party
    );
    assert_eq!(
        priced.largest_import_overlap_bytes,
        legacy.largest_import_overlap_bytes
    );
    assert_eq!(priced.retained_packet_bytes, legacy.retained_packet_bytes);
    assert_eq!(
        priced.cumulative_packet_bytes_per_party_bound,
        legacy.cumulative_packet_bytes_per_party_bound
    );
    assert_eq!(plan.digest(), digest);
    assert_eq!(
        plan.resources().combined_reservation_bytes,
        historical.combined_reservation_bytes
    );
    assert_eq!(
        plan.resources().private_material_bytes_total,
        historical.private_material_bytes_total
    );
    assert_eq!(budget.used_bytes(), baseline);
    let guard = ImportGuard::with_layout(layout, &budget).unwrap();
    assert_eq!(
        budget.used_bytes(),
        baseline + priced.guard_reservation_bytes
    );
    drop(guard);
    assert_eq!(budget.used_bytes(), baseline);
    let excess_slots = (MAX_ALLOCATION_BYTES - priced.combined_worker_reservation_bytes)
        / priced.largest_packet_bytes_bound
        + 2;
    assert!(matches!(
        plan.transport_resources_with_guard(excess_slots, layout),
        Err(Error::Resource)
    ));
    assert!(matches!(
        plan.transport_resources_with_guard(usize::MAX, layout),
        Err(Error::Resource)
    ));
}

#[test]
fn request_guard_imports_4097_fresh_contexts_then_rejects_same_nonce_new_context() {
    let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let dp = small_plan(&dealer, b"request-long-replay");
    let wp = small_plan(&worker, b"request-long-replay");
    let layout = ImportGuardLayout::for_requests(4097).unwrap();
    let mut guard = ImportGuard::new_indexed(layout.capacity(), &worker).unwrap();
    let baseline = worker.used_bytes();
    let mut first_nonce = [0; 32];
    for ordinal in 0..4097u64 {
        let mut ctx = context();
        ctx.operation[..8].copy_from_slice(&ordinal.to_le_bytes());
        // Every iteration issues entirely fresh one-use masks/triples/keys.
        let [a, b] = dp.issue_step(0, ctx).unwrap();
        drop(b);
        let packet = a.export_packet().unwrap();
        if ordinal == 0 {
            first_nonce = packet.nonce();
        }
        drop(
            wp.import_step_bytes(0, ctx, 0, packet.nonce(), packet.as_bytes(), &mut guard)
                .unwrap(),
        );
        assert_eq!(worker.used_bytes(), baseline);
    }
    let mut ctx = context();
    ctx.operation[..8].copy_from_slice(&u64::MAX.to_le_bytes());
    let [a, b] = dp.issue_step(0, ctx).unwrap();
    drop(b);
    let packet = a.export_packet().unwrap();
    let mut fresh = Zeroizing::new(packet.as_bytes().to_vec());
    // Model trusted issuance repeating ONLY the envelope nonce. Its fresh
    // material genuinely belongs to a different valid public context.
    fresh[48..80].copy_from_slice(&first_nonce);
    let end = fresh.len() - 32;
    let checksum = Sha256::digest(&fresh[..end]);
    fresh[end..].copy_from_slice(&checksum);
    {
        // Separate receiving session proves those bytes/context are valid; the
        // actual request-long guard is never retired or reset.
        let mut independent = ImportGuard::new(1, &worker).unwrap();
        drop(
            wp.import_step_bytes(0, ctx, 0, first_nonce, &fresh, &mut independent)
                .unwrap(),
        );
    }
    assert!(matches!(
        wp.import_step_bytes(0, ctx, 0, first_nonce, &fresh, &mut guard),
        Err(Error::Consumed)
    ));
    assert!(matches!(
        wp.import_step_bytes(0, ctx, 0, packet.nonce(), packet.as_bytes(), &mut guard),
        Err(Error::Resource)
    ));
    assert_eq!(worker.used_bytes(), baseline);
    drop(wp);
    assert_eq!(worker.used_bytes(), layout.reservation_bytes());
    drop(guard);
    drop(packet);
    drop(dp);
    assert_eq!(worker.used_bytes(), 0);
    assert_eq!(dealer.used_bytes(), 0);
}

#[test]
fn request_guard_survives_cancel_out_of_order_and_preparation_failure() {
    let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let dp = small_plan(&dealer, b"request-long-failures");
    let wp = small_plan(&worker, b"request-long-failures");
    let layout = ImportGuardLayout::for_requests(5000).unwrap();
    let pricing = wp.transport_resources_with_guard(1, layout).unwrap();
    let mut guard = ImportGuard::with_layout(layout, &worker).unwrap();
    let [a, b] = dp.issue_step(0, context()).unwrap();
    drop(b);
    let source = a.export_packet().unwrap();
    let retained = MaterialPacket::from_bytes(source.as_bytes(), &worker).unwrap();
    let material = wp
        .import_step_bytes(
            0,
            context(),
            0,
            source.nonce(),
            source.as_bytes(),
            &mut guard,
        )
        .unwrap();
    let mut runtime = wp.runtime(0, context(), &[0, 0]).unwrap();
    assert!(matches!(
        runtime.poll().unwrap(),
        Event::NeedMaterial { pc: 0 }
    ));
    let frame = match runtime.feed(material).unwrap() {
        Event::Frame(frame) => frame,
        _ => panic!("opening"),
    };
    assert!(worker.used_bytes() <= pricing.combined_worker_reservation_bytes);
    runtime.cancel();
    drop(runtime);
    assert!(matches!(
        wp.import_step_bytes(
            0,
            context(),
            0,
            source.nonce(),
            source.as_bytes(),
            &mut guard
        ),
        Err(Error::Consumed)
    ));
    drop(source);

    let mut waiting = wp.runtime(0, context(), &[0, 0]).unwrap();
    assert!(matches!(
        waiting.poll().unwrap(),
        Event::NeedMaterial { pc: 0 }
    ));
    let [a, b] = dp.issue_step(1, context()).unwrap();
    drop(b);
    let later = a.export_packet().unwrap();
    let delivered = MaterialPacket::from_bytes(later.as_bytes(), &worker).unwrap();
    let out_of_order = wp.import_step(0, context(), 0, later.nonce(), delivered, &mut guard);
    assert!(matches!(
        waiting.feed_result(out_of_order),
        Err(Error::Context)
    ));
    assert!(waiting.is_consumed());
    assert!(matches!(
        wp.import_step_bytes(1, context(), 0, later.nonce(), later.as_bytes(), &mut guard),
        Err(Error::Consumed)
    ));
    drop(waiting);
    drop(later);

    let [a, b] = dp.issue_step(0, context()).unwrap();
    drop(b);
    let fresh = a.export_packet().unwrap();
    assert!(matches!(
        wp.import_step_bytes(0, context(), 0, fresh.nonce(), &[], &mut guard),
        Err(Error::Resource)
    ));
    assert!(matches!(
        wp.import_step_bytes(0, context(), 0, fresh.nonce(), fresh.as_bytes(), &mut guard),
        Err(Error::Consumed)
    ));
    drop(fresh);
    drop(wp);
    assert_eq!(
        worker.used_bytes(),
        layout.reservation_bytes() + retained.as_bytes().len() + frame.as_bytes().len()
    );
    drop(guard);
    assert_eq!(
        worker.used_bytes(),
        retained.as_bytes().len() + frame.as_bytes().len()
    );
    drop((retained, frame, dp));
    assert_eq!(worker.used_bytes(), 0);
    assert_eq!(dealer.used_bytes(), 0);
}

#[test]
fn file_guard_prices_qwen_resident_overlap_with_disk_separate() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let plan = small_plan(&budget, b"file-replay-price");
    let baseline = budget.used_bytes();
    let small = plan.transport_resources(1, 2).unwrap();
    let r = ImportGuard::indexed_file_resources(3_530_000).unwrap();
    let file = plan.transport_resources_indexed_file(1, 3_530_000).unwrap();
    assert!(matches!(
        plan.transport_resources_indexed(1, 3_530_000),
        Err(Error::Resource)
    ));
    assert_eq!(file.guard_reservation_bytes, r.resident_bytes);
    assert_eq!(
        file.combined_worker_reservation_bytes,
        small.combined_worker_reservation_bytes - small.guard_reservation_bytes + r.resident_bytes
    );
    assert_eq!(
        file.combined_dealer_export_reservation_bytes,
        small.combined_dealer_export_reservation_bytes
    );
    assert_eq!(
        file.retained_frame_bytes_per_party,
        small.retained_frame_bytes_per_party
    );
    assert_eq!(file.retained_packet_bytes, small.retained_packet_bytes);
    assert_eq!(r.disk_bytes, 8_388_608 * 33);
    assert_eq!(budget.used_bytes(), baseline);
    for capacity in [0, usize::MAX] {
        assert!(matches!(
            plan.transport_resources_indexed_file(1, capacity),
            Err(Error::Resource)
        ));
    }
    assert!(matches!(
        plan.transport_resources_indexed_file(usize::MAX, 4),
        Err(Error::Resource)
    ));
}

#[test]
fn file_guard_rejects_same_nonce_across_sessions_after_cancel_and_burns_malformed() {
    let dealer = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let worker = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let dp = small_plan(&dealer, b"file-request-replay");
    let wp = small_plan(&worker, b"file-request-replay");
    let r = ImportGuard::indexed_file_resources(4).unwrap();
    let mut guard = ImportGuard::new_indexed_file(4, r.disk_bytes, &worker).unwrap();
    let [a, b] = dp.issue_step(0, context()).unwrap();
    drop(b);
    let packet = a.export_packet().unwrap();
    let nonce = packet.nonce();
    let retained = MaterialPacket::from_bytes(packet.as_bytes(), &worker).unwrap();
    let material = wp
        .import_step_bytes(0, context(), 0, nonce, packet.as_bytes(), &mut guard)
        .unwrap();
    drop(packet);
    let mut runtime = wp.runtime(0, context(), &[0, 0]).unwrap();
    assert!(matches!(
        runtime.poll().unwrap(),
        Event::NeedMaterial { pc: 0 }
    ));
    let frame = match runtime.feed(material).unwrap() {
        Event::Frame(frame) => frame,
        _ => panic!("opening"),
    };
    runtime.cancel();
    drop(runtime);
    let ctx = Context {
        session: [19; 32],
        operation: [20; 32],
        ..context()
    };
    let [a, b] = dp.issue_step(0, ctx).unwrap();
    drop(b);
    let packet = a.export_packet().unwrap();
    let mut fresh = Zeroizing::new(packet.as_bytes().to_vec());
    fresh[48..80].copy_from_slice(&nonce);
    let end = fresh.len() - 32;
    let checksum = Sha256::digest(&fresh[..end]);
    fresh[end..].copy_from_slice(&checksum);
    {
        let mut independent = ImportGuard::new_indexed(1, &worker).unwrap();
        drop(
            wp.import_step_bytes(0, ctx, 0, nonce, &fresh, &mut independent)
                .unwrap(),
        );
    }
    assert!(matches!(
        wp.import_step_bytes(0, ctx, 0, nonce, &fresh, &mut guard),
        Err(Error::Consumed)
    ));

    // Failure before constructing a MaterialPacket still burns the new nonce.
    assert!(matches!(
        wp.import_step_bytes(0, ctx, 0, packet.nonce(), &[], &mut guard),
        Err(Error::Resource)
    ));
    assert!(matches!(
        wp.import_step_bytes(0, ctx, 0, packet.nonce(), packet.as_bytes(), &mut guard),
        Err(Error::Consumed)
    ));
    drop(packet);
    let [a, b] = dp.issue_step(0, ctx).unwrap();
    drop(b);
    let packet = a.export_packet().unwrap();
    let mut malformed = Zeroizing::new(packet.as_bytes().to_vec());
    malformed[88] ^= 1;
    assert!(matches!(
        wp.import_step_bytes(0, ctx, 0, packet.nonce(), &malformed, &mut guard),
        Err(Error::Context)
    ));
    assert!(matches!(
        wp.import_step_bytes(0, ctx, 0, packet.nonce(), packet.as_bytes(), &mut guard),
        Err(Error::Consumed)
    ));
    drop(packet);
    drop(wp);
    assert_eq!(
        worker.used_bytes(),
        r.resident_bytes + retained.as_bytes().len() + frame.as_bytes().len()
    );
    drop(guard);
    assert_eq!(
        worker.used_bytes(),
        retained.as_bytes().len() + frame.as_bytes().len()
    );
    drop((frame, retained, dp));
    assert_eq!(worker.used_bytes(), 0);
    assert_eq!(dealer.used_bytes(), 0);
}
