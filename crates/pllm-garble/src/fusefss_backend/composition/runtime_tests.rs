use super::*;
use crate::fusefss_backend::MAX_ALLOCATION_BYTES;
use std::sync::atomic::Ordering;

fn context() -> Context {
    Context {
        plan: [4; 32],
        session: [5; 32],
        operation: [6; 32],
        first_tensor_index: 17,
    }
}
fn builder<'a>(bits: &[u8], budget: &'a Budget) -> Builder<'a> {
    Builder::new([7; 32], b"typed-test-contract", bits, budget).unwrap()
}

// Only this harness reconstructs. Dealer is external to both runtimes and
// issues only currently requested public step, never a whole-plan key bundle.
fn execute<'a>(plan: &Plan<'a>, inputs: [&[u64]; 2]) -> Result<[Output<'a>; 2], Error> {
    execute_counted(plan, inputs).map(|(outputs, _, _)| outputs)
}
fn execute_counted<'a>(
    plan: &Plan<'a>,
    inputs: [&[u64]; 2],
) -> Result<([Output<'a>; 2], usize, usize), Error> {
    let mut a = plan.runtime(0, context(), inputs[0])?;
    let mut b = plan.runtime(1, context(), inputs[1])?;
    let mut events = (a.poll()?, b.poll()?);
    let (mut frames, mut bytes) = (0, 0);
    loop {
        events = match events {
            (Event::NeedMaterial { pc: x }, Event::NeedMaterial { pc: y }) => {
                assert_eq!(x, y);
                let [ma, mb] = plan.issue_step(x, context())?;
                (a.feed(ma)?, b.feed(mb)?)
            }
            (Event::Frame(fa), Event::Frame(fb)) => {
                frames += 2;
                bytes += fa.as_bytes().len() + fb.as_bytes().len();
                (a.advance(fb.as_bytes())?, b.advance(fa.as_bytes())?)
            }
            (Event::Output(oa), Event::Output(ob)) => {
                assert!(a.is_consumed() && b.is_consumed());
                return Ok(([oa, ob], frames, bytes));
            }
            _ => panic!("public schedules diverged"),
        };
    }
}
fn reconstruct(plan: &Plan<'_>, pair: &[Output<'_>; 2]) -> Vec<u64> {
    pair[0]
        .shares()
        .iter()
        .zip(pair[1].shares())
        .enumerate()
        .map(|(i, (&a, &b))| {
            if plan.output_is_xor(i).unwrap() {
                a ^ b
            } else {
                a.wrapping_add(b) & mask(plan.output_bits(i).unwrap())
            }
        })
        .collect()
}

#[test]
fn mixed_width_lookup_register_runtime_and_repeated_lane_oracle() {
    for (k, ell) in [(3, 50), (4, 2), (3, 3)] {
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let m = mask(ell);
        let values = [m, 0, 1, m - 1];
        let mut b = builder(&[k], &budget);
        let table = b.table_mixed(k, ell, &values).unwrap();
        let out = b.lookup(0, table).unwrap();
        assert_eq!(b.registers[out].bits, ell);
        assert_eq!(b.registers[out].domain, Domain::Arithmetic);
        let plan = b.finish(&[out]).unwrap();
        assert_eq!(plan.output_bits(0).unwrap(), ell);
        for x in 0..1u64 << k {
            let a = [mask(k)];
            let c = [x.wrapping_sub(a[0]) & mask(k)];
            let result = execute(&plan, [&a, &c]).unwrap();
            assert_eq!(reconstruct(&plan, &result), [values.get(x as usize).copied().unwrap_or(0)]);
        }
        let repeated = plan.repeat(2).unwrap();
        assert_eq!(repeated.output_bits(1).unwrap(), ell);
        let result = execute(&repeated, [&[0, 0], &[0, 3]]).unwrap();
        assert_eq!(reconstruct(&repeated, &result), [m, m - 1]);
        drop((result, repeated));
        assert_eq!(budget.used_bytes(), 0);
    }
}

#[test]
fn mixed_width_builder_rejects_input_mismatch_and_v2_equal_plan_is_distinct() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut wrong = builder(&[4], &budget);
    let t = wrong.table_mixed(3, 50, &[1]).unwrap();
    let before = (wrong.code.len(), wrong.registers.len(), wrong.lookup_chunks);
    assert!(matches!(wrong.lookup(0, t), Err(Error::Domain)));
    assert_eq!((wrong.code.len(), wrong.registers.len(), wrong.lookup_chunks), before);
    let mut old = builder(&[3], &budget);
    let t = old.table(3, &[1, 2]).unwrap();
    let o = old.lookup(0, t).unwrap();
    let old = old.finish(&[o]).unwrap();
    let mut new = builder(&[3], &budget);
    let t = new.table_mixed(3, 3, &[1, 2]).unwrap();
    let o = new.lookup(0, t).unwrap();
    let new = new.finish(&[o]).unwrap();
    assert_ne!(old.digest(), new.digest());
    assert_eq!(format!("{:?}", old.code), format!("{:?}", new.code));
    assert_eq!(format!("{:?}", old.registers), format!("{:?}", new.registers));
}

// Ordinary regression oracle for the pre-extraction comparison sequence. Keep
// this independent of compare_xor_inner so failure-state changes remain visible.
fn legacy_compare_reference(
    b: &mut Builder<'_>,
    value: Value,
    signed: bool,
    threshold: i64,
) -> Result<Value, Error> {
    b.room(2)?;
    let r = b.arithmetic(value)?;
    if if signed {
        threshold < -(1i64 << (r.bits - 1)) || threshold >= 1i64 << (r.bits - 1)
    } else {
        threshold < 0 || threshold as u64 > 1u64 << r.bits
    } {
        return Err(Error::Domain);
    }
    b.lease.budget.allocation()?;
    let descriptor =
        Descriptor::simple_comparison(r.bits, signed, threshold).map_err(descriptor_error)?;
    let c = predicates::resources(&descriptor)?;
    let conversion = b.conversion_cost(1, r.bits, conversions::Operation::BooleanToArithmetic)?;
    let work = c.dcf_evaluations_per_party * r.bits as usize
        + descriptor.shape().vm_ops
        + c.triples_per_party
        + conversion.triples;
    if b.resources.cumulative_work.checked_add(work + 2).ok_or(Error::Resource)? >= MAX_WORK {
        return Err(Error::Resource);
    }
    b.charge(NativeCost {
        peak: c.combined_reservation_bytes,
        keys: c.dcf_keys_per_party,
        evaluations: c.dcf_evaluations_per_party,
        triples: c.triples_per_party,
        frames: c.frames_per_party,
        frame_bytes: c.total_peer_frame_bytes / 2,
        private_bytes_total: {
            let shape = descriptor.shape();
            let bits = shape.vm_ops
                .checked_sub(shape.queries + shape.boolean_xors + shape.boolean_ands)
                .ok_or(Error::Domain)?;
            let key = crate::compact_dcf::RingComparison::resources(r.bits, 1)
                .map_err(crate::fusefss_backend::primitive_error)?;
            2 * (c.dcf_keys_per_party * key.encoded_key_bytes
                + 8 + bits * 8
                + c.triples_per_party * crate::shared_wide_product::ring::TRIPLE_BYTES)
        },
        work: work - conversion.triples,
        public_copy_bytes_total: 0,
    })?;
    let xor = b.push(
        Instruction::Predicate(value, signed, threshold),
        Register { bits: 1, domain: Domain::Xor },
    )?;
    b.convert(xor, conversions::Operation::BooleanToArithmetic, r.bits)
}

fn assert_comparison_builder_state(a: &Builder<'_>, b: &Builder<'_>) {
    assert_eq!(a.source, b.source);
    assert_eq!(a.inputs, b.inputs);
    assert_eq!(format!("{:?}", a.code), format!("{:?}", b.code));
    assert_eq!(format!("{:?}", a.registers), format!("{:?}", b.registers));
    assert_eq!(a.outputs, b.outputs);
    assert_eq!(a.lookup_chunks, b.lookup_chunks);
    assert_eq!(format!("{:?}", a.resources), format!("{:?}", b.resources));
    assert_eq!(a.hash.clone().finalize(), b.hash.clone().finalize());
    assert_eq!(a.lease.budget.used_bytes(), b.lease.budget.used_bytes());
    assert_eq!(
        a.lease.budget.fail_after.load(Ordering::SeqCst),
        b.lease.budget.fail_after.load(Ordering::SeqCst),
    );
}

#[test]
fn legacy_comparison_encoding_ids_digest_resources_and_output_order_stay_identical() {
    for bits in [1, 5, 50] {
        let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let reference_budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
        let mut actual = builder(&[bits], &budget);
        let mut reference = builder(&[bits], &reference_budget);
        let mut outputs = Vec::new();
        for (signed, threshold) in [
            (true, -(1i64 << (bits - 1))),
            (true, 0),
            (true, (1i64 << (bits - 1)) - 1),
            (false, 0),
            (false, 1),
            (false, 1i64 << bits),
        ] {
            let result = if signed {
                actual.lt_signed(0, threshold)
            } else {
                actual.lt_unsigned(0, threshold as u64)
            };
            assert_eq!(result, legacy_compare_reference(&mut reference, 0, signed, threshold));
            outputs.push(result.unwrap());
            assert_comparison_builder_state(&actual, &reference);
        }
        outputs.reverse();
        outputs.push(outputs[0]);
        let actual = actual.finish(&outputs).unwrap();
        let reference = reference.finish(&outputs).unwrap();
        assert_eq!(actual.outputs, outputs);
        assert_eq!(actual.outputs, reference.outputs);
        assert_eq!(actual.digest(), reference.digest());
        assert_eq!(format!("{:?}", actual.resources()), format!("{:?}", reference.resources()));
    }
}

// Literals captured with Rust 1.85.1, aarch64-apple-darwin, ordinary Cargo test
// profile, current lockfile and repository .cargo/config.toml flags. The frozen
// golden still requires the six-command BEFORE packet to pass. Compiler/profile
// changes require deliberate baseline review, not silent golden regeneration.
// This is not a historical repr(Rust) ABI guarantee, SourceWork/private-material
// authority, or physical-erasure proof. No material is issued by this test.
#[test]
fn legacy_current_profile_layout_resource_digest_baseline() {
    use std::mem::{align_of, size_of};

    fn field<T>() -> (usize, usize) {
        (size_of::<T>(), align_of::<T>())
    }
    fn payload(fields: &[(usize, usize)]) -> (usize, usize) {
        (
            fields.iter().map(|x| x.0).sum(),
            fields.iter().map(|x| x.1).max().unwrap_or(1),
        )
    }
    fn observe<T>(name: &'static str, bounds: &[(usize, usize)]) -> (&'static str, usize, usize) {
        let s = size_of::<T>();
        let a = align_of::<T>();
        assert!(a.is_power_of_two());
        assert_eq!(s % a, 0, "{name}");
        for &(minimum, alignment) in bounds {
            assert!(s >= minimum, "{name}: field/payload bound");
            assert!(a >= alignment, "{name}: field alignment");
        }
        println!("legacy-baseline layout {name} size={s} align={a}");
        (name, s, a)
    }

    // Each enum payload has an independent lower bound, never a sum across
    // mutually exclusive variants. Option bounds permit niche optimization.
    // 'static is only a layout parameter; the fixture borrows a local Budget.
    let layouts = [
        observe::<Primitive<'static>>("Primitive", &[
            field::<conversions::Party<'static>>(),
            field::<predicates::Party<'static>>(),
            field::<lookup::Party<'static>>(),
            payload(&[field::<crate::fusefss_backend::Party<'static>>(), field::<bool>()]),
            field::<Box<one_hot::Party<'static>>>(),
            field::<Box<BoundedLookup<'static>>>(),
        ]),
        observe::<Option<Primitive<'static>>>("OptionPrimitive", &[
            field::<Primitive<'static>>(),
        ]),
        observe::<Material<'static>>("Material", &[payload(&[
            field::<[u8; 32]>(), field::<[u8; 32]>(), field::<usize>(),
            field::<u8>(), field::<Primitive<'static>>(),
        ])]),
        observe::<Execution<'static>>("Execution", &[payload(&[
            field::<Zeroizing<Vec<u64>>>(), field::<usize>(),
            field::<Option<Primitive<'static>>>(),
        ])]),
        observe::<Option<Execution<'static>>>("OptionExecution", &[
            field::<Execution<'static>>(),
        ]),
        observe::<Runtime<'static, 'static>>("Runtime", &[payload(&[
            field::<&'static Plan<'static>>(), field::<Context>(), field::<u8>(),
            field::<Option<Execution<'static>>>(), field::<Lease<'static>>(),
        ])]),
        observe::<OwnedRuntime<'static>>("OwnedRuntime", &[payload(&[
            field::<Arc<Plan<'static>>>(), field::<Context>(), field::<u8>(),
            field::<Option<Execution<'static>>>(), field::<Lease<'static>>(),
        ])]),
        observe::<Instruction>("Instruction", &[
            field::<u64>(), field::<Value>(), field::<usize>(),
            payload(&[field::<Value>(), field::<Value>()]),
            payload(&[field::<Value>(), field::<u64>()]),
            payload(&[field::<Value>(), field::<conversions::Operation>()]),
            payload(&[field::<Value>(), field::<bool>(), field::<i64>()]),
            payload(&[field::<Value>(), field::<Value>(), field::<Value>()]),
            payload(&[field::<Value>(), field::<usize>()]),
        ]),
        observe::<Builder<'static>>("Builder", &[payload(&[
            field::<[u8; 32]>(), field::<Sha256>(), field::<Vec<u8>>(),
            field::<Vec<Instruction>>(), field::<Vec<Register>>(),
            field::<Vec<Value>>(), field::<Vec<TableOwner<'static>>>(),
            field::<usize>(), field::<Resources>(), field::<Lease<'static>>(),
        ])]),
        observe::<Plan<'static>>("Plan", &[payload(&[
            field::<[u8; 32]>(), field::<[u8; 32]>(), field::<Vec<u8>>(),
            field::<Vec<Instruction>>(), field::<Vec<Register>>(),
            field::<Vec<Value>>(), field::<Vec<TableOwner<'static>>>(),
            field::<usize>(), field::<usize>(), field::<Resources>(),
            field::<Lease<'static>>(),
        ])]),
    ];
    println!("legacy-baseline layouts={layouts:?}");

    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = builder(&[5], &budget);
    let square = b.multiply(0, 0).unwrap();
    let signed = b.lt_signed(0, -1).unwrap();
    let unsigned = b.lt_unsigned(0, 9).unwrap();
    let chosen = b.select(unsigned, square, 0).unwrap();
    let p = b.finish(&[signed, unsigned, chosen]).unwrap();
    let r = p.resources();
    let runtime_size = size_of::<Runtime<'static, 'static>>();
    let execution_size = size_of::<Execution<'static>>();
    let owner = owner_bytes(r.registers, p.output_count());
    assert_eq!(
        owner,
        runtime_size + execution_size + 4096 + 8 * (r.registers + p.output_count()),
    );
    assert_eq!(r.register_owner_bytes_per_party, owner);
    let resources = format!("{r:?}");
    let digest = p.digest();
    let steps: Vec<_> = (0..r.instructions)
        .map(|pc| p.step_transport_resources(pc)).collect();
    let transport = p.transport_resources(1, 32).unwrap();
    println!("legacy-baseline runtime_quote SRuntime={runtime_size} SExecution={execution_size} owner={owner}");
    println!("legacy-baseline resources={resources}");
    println!("legacy-baseline digest={digest:?}");
    println!("legacy-baseline steps={steps:?}");
    println!("legacy-baseline transport={transport:?}");
    // Measured public fixture observations, not expectations derived from the
    // current implementation. Keep unchanged through later adapter changes.
    #[cfg(all(target_arch = "aarch64", target_os = "macos", target_pointer_width = "64"))]
    {
        assert_eq!(layouts, [
            ("Primitive", 424, 8),
            ("OptionPrimitive", 424, 8),
            ("Material", 504, 8),
            ("Execution", 456, 8),
            ("OptionExecution", 456, 8),
            ("Runtime", 592, 8),
            ("OwnedRuntime", 592, 8),
            ("Instruction", 56, 8),
            ("Builder", 480, 8),
            ("Plan", 408, 8),
        ]);
        assert_eq!((runtime_size, execution_size, owner), (592, 456, 5224));
        assert_eq!(resources, concat!(
            "Resources { instructions: 6, registers: 7, secret_steps: 6, ",
            "dcf_keys_per_party: 4, dcf_evaluations_per_party: 4, triples_per_party: 6, ",
            "frames_per_party: 8, frame_bytes_per_party: 752, dcf_keys_total: 8, ",
            "dcf_evaluations_total: 8, triples_total: 12, frames_total: 16, ",
            "frame_bytes_total: 1504, private_material_bytes_total: 1648, ",
            "public_table_copy_bytes_total: 0, cumulative_work: 50, ",
            "plan_reservation_bytes: 2623968, template_construction_bytes: 0, ",
            "template_copy_bytes: 0, public_table_reservation_bytes: 0, ",
            "register_owner_bytes_per_party: 5224, largest_primitive_reservation_bytes: 28042, ",
            "retained_frame_overlap_bytes: 368, combined_reservation_bytes: 2662826 }",
        ));
        assert_eq!(digest, [
            239, 215, 175, 113, 20, 160, 76, 70, 113, 194, 250, 30, 88, 123, 229, 4,
            177, 41, 113, 75, 145, 20, 140, 175, 79, 239, 30, 5, 65, 104, 30, 161,
        ]);
        assert_eq!(format!("{steps:?}"), concat!(
            "[Ok(StepTransportResources { packet_bytes_bound: 144, ",
            "decoded_party_reservation_bytes: 4872, import_temporary_bytes: 0, ",
            "import_overlap_bytes: 5016, export_overlap_bytes: 5016 }), ",
            "Ok(StepTransportResources { packet_bytes_bound: 636, ",
            "decoded_party_reservation_bytes: 9120, import_temporary_bytes: 65536, ",
            "import_overlap_bytes: 75292, export_overlap_bytes: 9756 }), ",
            "Ok(StepTransportResources { packet_bytes_bound: 144, ",
            "decoded_party_reservation_bytes: 4872, import_temporary_bytes: 0, ",
            "import_overlap_bytes: 5016, export_overlap_bytes: 5016 }), ",
            "Ok(StepTransportResources { packet_bytes_bound: 636, ",
            "decoded_party_reservation_bytes: 9120, import_temporary_bytes: 65536, ",
            "import_overlap_bytes: 75292, export_overlap_bytes: 9756 }), ",
            "Ok(StepTransportResources { packet_bytes_bound: 144, ",
            "decoded_party_reservation_bytes: 4872, import_temporary_bytes: 0, ",
            "import_overlap_bytes: 5016, export_overlap_bytes: 5016 }), ",
            "Ok(StepTransportResources { packet_bytes_bound: 144, ",
            "decoded_party_reservation_bytes: 4872, import_temporary_bytes: 0, ",
            "import_overlap_bytes: 5016, export_overlap_bytes: 5016 })]",
        ));
        assert_eq!(format!("{transport:?}"), concat!(
            "TransportResources { secret_steps: 6, cumulative_packet_bytes_per_party_bound: 1848, ",
            "largest_packet_bytes_bound: 636, largest_import_overlap_bytes: 75292, ",
            "largest_export_overlap_bytes: 9756, retained_packet_bytes: 636, ",
            "retained_frame_bytes_per_party: 184, guard_reservation_bytes: 1056, ",
            "combined_worker_reservation_bytes: 2706360, ",
            "combined_dealer_export_reservation_bytes: 2653918 }",
        ));
    }
    drop(p);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn legacy_comparison_errors_and_partial_mutations_match_reference() {
    for bits in [1, 5, 50] {
        for signed in [false, true] {
            for scenario in 0..19 {
                let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
                let reference_budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
                let mut actual = builder(&[bits], &budget);
                let mut reference = builder(&[bits], &reference_budget);
                let mut value = 0;
                let mut threshold = 0;
                let d = Descriptor::simple_comparison(bits, signed, threshold).unwrap();
                let c = predicates::resources(&d).unwrap();
                let conversion = actual.conversion_cost(
                    1, bits, conversions::Operation::BooleanToArithmetic,
                ).unwrap();
                let work = c.dcf_evaluations_per_party * bits as usize
                    + d.shape().vm_ops + c.triples_per_party + conversion.triples;
                for b in [&mut actual, &mut reference] {
                    match scenario {
                        0 => value = usize::MAX,
                        1 => b.registers[0].domain = Domain::Xor,
                        2 => threshold = if signed { -(1i64 << (bits - 1)) - 1 } else { -1 },
                        3 => threshold = if signed { 1i64 << (bits - 1) } else { (1i64 << bits) + 1 },
                        4 => b.code.resize(MAX_INSTRUCTIONS - 1, Instruction::Constant(0)),
                        5 => b.registers.resize(MAX_REGISTERS - 1, Register { bits, domain: Domain::Arithmetic }),
                        6 => b.code.resize(MAX_INSTRUCTIONS - 2, Instruction::Constant(0)),
                        7 => b.registers.resize(MAX_REGISTERS - 2, Register { bits, domain: Domain::Arithmetic }),
                        8 => b.resources.cumulative_work = MAX_WORK - work - 2,
                        9 => b.resources.cumulative_work = MAX_WORK - work - 3,
                        10 => b.resources.cumulative_work = usize::MAX,
                        11 => b.resources.secret_steps = usize::MAX,
                        // Predicate commits; conversion charge then fails.
                        12 => b.resources.secret_steps = usize::MAX - 1,
                        13..=15 => b.lease.budget.fail_after.store(scenario - 13, Ordering::SeqCst),
                        16 => {
                            b.code.resize(MAX_INSTRUCTIONS - 1, Instruction::Constant(0));
                            value = usize::MAX;
                            b.lease.budget.fail_after.store(0, Ordering::SeqCst);
                        }
                        17 => {
                            value = usize::MAX;
                            b.lease.budget.fail_after.store(0, Ordering::SeqCst);
                        }
                        18 => {
                            threshold = i64::MAX;
                            b.lease.budget.fail_after.store(0, Ordering::SeqCst);
                        }
                        _ => unreachable!(),
                    }
                }
                let result = if signed {
                    actual.lt_signed(value, threshold)
                } else {
                    actual.lt_unsigned(value, threshold as u64)
                };
                // Unsigned wrappers reject >i64::MAX before room, including -1
                // cast above. Model that original wrapper separately here.
                let expected = if !signed && threshold as u64 > i64::MAX as u64 {
                    Err(Error::Domain)
                } else {
                    legacy_compare_reference(&mut reference, value, signed, threshold)
                };
                assert_eq!(result, expected, "bits={bits} signed={signed} scenario={scenario}");
                assert_comparison_builder_state(&actual, &reference);
            }
        }
    }
}

#[test]
fn xor_comparison_reuses_handle_for_two_fresh_mixed_width_b2a_steps() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    for bits in [1, 5, 50] {
        for (signed, threshold) in [
            (true, -(1i64 << (bits - 1))),
            (true, 0),
            (true, (1i64 << (bits - 1)) - 1),
            (false, 0),
            (false, 1),
            (false, 1i64 << bits),
        ] {
            let mut b = builder(&[bits], &budget);
            let xor = if signed {
                b.lt_signed_xor(0, threshold).unwrap()
            } else {
                b.lt_unsigned_xor(0, threshold as u64).unwrap()
            };
            let predicate_resources = b.resources;
            assert_eq!(b.code.len(), 1);
            assert_eq!(b.registers[xor.0].bits, 1);
            assert_eq!(b.registers[xor.0].domain, Domain::Xor);
            assert_eq!(predicate_resources.secret_steps, 1);
            let narrow = b.b2a(xor, 12).unwrap();
            let wide = b.b2a(xor, 50).unwrap();
            assert_eq!((xor.0, narrow, wide), (1, 2, 3));
            let p = b.finish(&[wide, xor.0, narrow, wide]).unwrap();
            assert_eq!(p.material_steps().collect::<Vec<_>>(), [0, 1, 2]);
            assert!(matches!(p.code[1], Instruction::Convert(1, conversions::Operation::BooleanToArithmetic)));
            assert!(matches!(p.code[2], Instruction::Convert(1, conversions::Operation::BooleanToArithmetic)));
            assert_ne!(p.step_context(context(), 1).operation, p.step_context(context(), 2).operation);
            let c12 = conversions::resources(p.conversion_spec(1).unwrap()).unwrap();
            let c50 = conversions::resources(p.conversion_spec(2).unwrap()).unwrap();
            let r = p.resources();
            assert_eq!(r.secret_steps, 3);
            assert_eq!(r.dcf_keys_total, predicate_resources.dcf_keys_total + 2 * (c12.dcf_keys_per_party + c50.dcf_keys_per_party));
            assert_eq!(r.dcf_evaluations_total, predicate_resources.dcf_evaluations_total + 2 * (c12.dcf_evaluations_per_party + c50.dcf_evaluations_per_party));
            assert_eq!(r.triples_total, predicate_resources.triples_total + 2 * (c12.triples + c50.triples));
            assert_eq!(r.private_material_bytes_total, predicate_resources.private_material_bytes_total + c12.private_material_bytes_total + c50.private_material_bytes_total);
            assert_eq!(r.cumulative_work, predicate_resources.cumulative_work + NativeCost::conversion(c12, 1).work + NativeCost::conversion(c50, 1).work + 2);
            let values: Vec<u64> = if bits <= 5 {
                (0..1u64 << bits).collect()
            } else {
                vec![0, 1, (1u64 << 49) - 1, 1u64 << 49, (1u64 << 49) + 1, mask(bits) - 1, mask(bits)]
            };
            for value in values {
                let share = mask(bits) - 1;
                let (out, frames, bytes) = execute_counted(
                    &p, [&[share], &[value.wrapping_sub(share) & mask(bits)]],
                ).unwrap();
                let signed_value = if value >= 1u64 << (bits - 1) {
                    value as i64 - (1i64 << bits)
                } else {
                    value as i64
                };
                let expected = u64::from(if signed { signed_value < threshold } else { value < threshold as u64 });
                assert_eq!(reconstruct(&p, &out), [expected; 4]);
                assert_eq!(frames, r.frames_total);
                assert_eq!(bytes, r.frame_bytes_total);
            }
        }
    }
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn xor_only_preflights_omit_b2a_and_reject_without_mutation() {
    for bits in [1, 5, 50] {
        for signed in [false, true] {
            for scenario in 0..10 {
                let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
                let reference_budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
                let mut b = builder(&[bits], &budget);
                let mut unchanged = builder(&[bits], &reference_budget);
                let d = Descriptor::simple_comparison(bits, signed, 0).unwrap();
                let c = predicates::resources(&d).unwrap();
                let work = c.dcf_evaluations_per_party * bits as usize
                    + d.shape().vm_ops + c.triples_per_party;
                let mut value = 0;
                let mut threshold = 0;
                for owner in [&mut b, &mut unchanged] {
                    match scenario {
                        0 => value = usize::MAX,
                        1 => owner.registers[0].domain = Domain::Xor,
                        2 => threshold = if signed { -(1i64 << (bits - 1)) - 1 } else { -1 },
                        3 => threshold = if signed { 1i64 << (bits - 1) } else { (1i64 << bits) + 1 },
                        4 => owner.code.resize(MAX_INSTRUCTIONS, Instruction::Constant(0)),
                        5 => owner.registers.resize(MAX_REGISTERS, Register { bits, domain: Domain::Arithmetic }),
                        6 => owner.resources.cumulative_work = MAX_WORK - work - 1,
                        7 => owner.resources.cumulative_work = usize::MAX,
                        8 => owner.lease.budget.fail_after.store(0, Ordering::SeqCst),
                        9 => owner.resources.secret_steps = usize::MAX,
                        _ => unreachable!(),
                    }
                }
                let result = if signed {
                    b.lt_signed_xor(value, threshold)
                } else {
                    b.lt_unsigned_xor(value, threshold as u64)
                };
                let expected = match scenario {
                    0..=3 => Error::Domain,
                    8 => Error::Allocation,
                    _ => Error::Resource,
                };
                assert!(matches!(result, Err(error) if error == expected));
                // Valid arguments reach exactly one explicit descriptor admission
                // before work/charge rejection. Invalid arguments reach none.
                if matches!(scenario, 6 | 7 | 9) {
                    // Unlimited (-1) failpoint remains unchanged on admission.
                    assert_eq!(budget.fail_after.load(Ordering::SeqCst), -1);
                }
                assert_comparison_builder_state(&b, &unchanged);
            }
            let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
            let mut b = builder(&[bits], &budget);
            let d = Descriptor::simple_comparison(bits, signed, 0).unwrap();
            let c = predicates::resources(&d).unwrap();
            let work = c.dcf_evaluations_per_party * bits as usize
                + d.shape().vm_ops + c.triples_per_party;
            b.resources.cumulative_work = MAX_WORK - work - 2;
            b.code.resize(MAX_INSTRUCTIONS - 1, Instruction::Constant(0));
            b.registers.resize(MAX_REGISTERS - 1, Register { bits, domain: Domain::Arithmetic });
            budget.fail_after.store(1, Ordering::SeqCst);
            let xor = if signed {
                b.lt_signed_xor(0, 0).unwrap()
            } else {
                b.lt_unsigned_xor(0, 0).unwrap()
            };
            assert_eq!(xor.0, MAX_REGISTERS - 1);
            assert_eq!(b.code.len(), MAX_INSTRUCTIONS);
            assert_eq!(b.resources.cumulative_work, MAX_WORK - 1);
            assert_eq!(budget.fail_after.load(Ordering::SeqCst), 0);
        }
    }
}

#[test]
fn explicit_b2a_delegates_domain_width_and_failure_state_checks() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let reference_budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = builder(&[5], &budget);
    let mut reference = builder(&[5], &reference_budget);
    let xor = b.lt_signed_xor(0, 0).unwrap();
    let reference_xor = reference.lt_signed_xor(0, 0).unwrap();
    for (value, bits) in [(usize::MAX, 12), (0, 12), (xor.0, 0), (xor.0, 51)] {
        assert_eq!(
            b.b2a(XorValue(value), bits),
            reference.convert(value, conversions::Operation::BooleanToArithmetic, bits),
        );
        assert_comparison_builder_state(&b, &reference);
    }
    assert_eq!(b.b2a(xor, 12), reference.convert(reference_xor.0, conversions::Operation::BooleanToArithmetic, 12));
    assert_comparison_builder_state(&b, &reference);
    // This typed value is a reusable register handle, not a consumed key owner.
    assert_eq!(b.b2a(xor, 50), reference.convert(reference_xor.0, conversions::Operation::BooleanToArithmetic, 50));
    assert_comparison_builder_state(&b, &reference);
}

#[test]
fn reused_xor_handle_has_distinct_material_steps_and_old_b2a_frame_replay_burns() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = builder(&[5], &budget);
    let xor = b.lt_signed_xor(0, 0).unwrap();
    let narrow = b.b2a(xor, 12).unwrap();
    let wide = b.b2a(xor, 50).unwrap();
    let p = b.finish(&[narrow, wide]).unwrap();
    let mut a = p.runtime(0, context(), &[29]).unwrap();
    let mut b = p.runtime(1, context(), &[0]).unwrap();
    let [ma, mb] = p.issue_step(0, context()).unwrap();
    let mut events = (a.feed(ma).unwrap(), b.feed(mb).unwrap());
    loop {
        events = match events {
            (Event::Frame(fa), Event::Frame(fb)) => (
                a.advance(fb.as_bytes()).unwrap(),
                b.advance(fa.as_bytes()).unwrap(),
            ),
            (Event::NeedMaterial { pc: 1 }, Event::NeedMaterial { pc: 1 }) => break,
            _ => panic!("predicate schedule diverged"),
        };
    }
    // Separate issuance calls, separate consuming envelopes for each role/PC.
    let [ma12, mb12] = p.issue_step(1, context()).unwrap();
    let [ma50, mb50] = p.issue_step(2, context()).unwrap();
    assert_eq!((ma12.pc, mb12.pc, ma50.pc, mb50.pc), (1, 1, 2, 2));
    assert_eq!((ma12.role, mb12.role, ma50.role, mb50.role), (0, 1, 0, 1));
    assert_ne!(ma12.operation, ma50.operation);
    assert_eq!(ma12.operation, mb12.operation);
    assert_eq!(ma50.operation, mb50.operation);
    assert!(matches!(&ma12.primitive, Primitive::Conversion(_)));
    assert!(matches!(&ma50.primitive, Primitive::Conversion(_)));
    let Event::Frame(fa12) = a.feed(ma12).unwrap() else { panic!() };
    let Event::Frame(fb12) = b.feed(mb12).unwrap() else { panic!() };
    assert!(matches!(a.advance(fb12.as_bytes()), Ok(Event::NeedMaterial { pc: 2 })));
    assert!(matches!(b.advance(fa12.as_bytes()), Ok(Event::NeedMaterial { pc: 2 })));
    let fresh_a = a.feed(ma50).unwrap();
    let fresh_b = b.feed(mb50).unwrap();
    // Old conversion's peer frame cannot consume fresh conversion material.
    assert!(matches!(a.advance(fb12.as_bytes()), Err(Error::Context)));
    assert!(matches!(b.advance(fa12.as_bytes()), Err(Error::Context)));
    assert!(a.is_consumed() && b.is_consumed());
    assert!(matches!(a.poll(), Err(Error::Consumed)));
    assert!(matches!(b.poll(), Err(Error::Consumed)));
    drop((a, b, fresh_a, fresh_b, fa12, fb12));
    assert_eq!(budget.used_bytes(), p.resources().plan_reservation_bytes);
}

#[test]
fn separate_b2a_material_packets_have_fresh_issuances_and_one_use_import_claims() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = builder(&[5], &budget);
    let xor = b.lt_unsigned_xor(0, 16).unwrap();
    let narrow = b.b2a(xor, 12).unwrap();
    let wide = b.b2a(xor, 50).unwrap();
    let p = b.finish(&[narrow, wide]).unwrap();
    let mut guard = wire::ImportGuard::new_indexed(4, &budget).unwrap();
    let [a12, b12] = p.issue_step(1, context()).unwrap();
    let [a50, b50] = p.issue_step(2, context()).unwrap();
    let packets12 = [a12.export_packet().unwrap(), b12.export_packet().unwrap()];
    let packets50 = [a50.export_packet().unwrap(), b50.export_packet().unwrap()];
    // One nonce identifies both roles of one fresh issuance, never both PCs.
    assert_eq!(packets12[0].nonce(), packets12[1].nonce());
    assert_eq!(packets50[0].nonce(), packets50[1].nonce());
    assert_ne!(packets12[0].nonce(), packets50[0].nonce());
    for (pc, packets) in [(1, packets12), (2, packets50)] {
        for (role, packet) in packets.into_iter().enumerate() {
            let imported = p.import_step_bytes(
                pc, context(), role as u8, packet.nonce(), packet.as_bytes(), &mut guard,
            ).unwrap();
            assert_eq!(imported.pc, pc);
            assert_eq!(imported.role, role as u8);
            drop(imported);
            assert!(matches!(
                p.import_step_bytes(
                    pc, context(), role as u8, packet.nonce(), packet.as_bytes(), &mut guard,
                ),
                Err(Error::Consumed),
            ));
        }
    }
}

#[test]
fn local_ring_widths_constants_and_native_output_leases() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = builder(&[8, 8], &budget);
    let x = b.input(0).unwrap();
    let y = b.input(1).unwrap();
    let add = b.add(x, y).unwrap();
    let sub = b.sub(x, y).unwrap();
    let product = b.mul_public(sub, u64::MAX).unwrap();
    let narrow = b.narrow(add, 3).unwrap();
    let constant = b.constant(8, 193).unwrap();
    assert_eq!(b.add(x, narrow), Err(Error::Domain));
    assert_eq!(b.narrow(x, 9), Err(Error::Domain));
    let p = b.finish(&[add, sub, product, narrow, constant]).unwrap();
    let out = execute(&p, [&[211, 8], &[100, 250]]).unwrap();
    assert_eq!(reconstruct(&p, &out), [57, 53, 203, 1, 193]);
    assert_eq!(out[0].shares()[4], 193);
    assert_eq!(out[1].shares()[4], 0);
    drop(p);
    assert_eq!(budget.used_bytes(), 2 * 5 * 8);
    drop(out);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn mixed_width_protected_extensions_and_exact_products() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = builder(&[5], &budget);
    let x = b.input(0).unwrap();
    let z = b.convert(x, conversions::Operation::ZeroExtend, 9).unwrap();
    let s = b
        .convert(
            x,
            conversions::Operation::SignExtend {
                range: conversions::SignedRange::full_ring(5).unwrap(),
            },
            9,
        )
        .unwrap();
    let t = b
        .convert(
            s,
            conversions::Operation::Tr {
                shift: 2,
                range: conversions::SignedRange::full_ring(9).unwrap(),
            },
            7,
        )
        .unwrap();
    let a = b
        .convert(
            s,
            conversions::Operation::Ars {
                shift: 2,
                range: conversions::SignedRange::full_ring(9).unwrap(),
            },
            9,
        )
        .unwrap();
    let square = b.multiply(s, s).unwrap();
    let p = b.finish(&[z, s, t, a, square]).unwrap();
    for value in 0..32u64 {
        let share = 19;
        let other = value.wrapping_sub(share) & 31;
        let pair = execute(&p, [&[share], &[other]]).unwrap();
        let signed = if value >= 16 {
            value as i64 - 32
        } else {
            value as i64
        };
        assert_eq!(
            reconstruct(&p, &pair),
            [
                value,
                signed as u64 & 511,
                (signed >> 2) as u64 & 127,
                (signed >> 2) as u64 & 511,
                (signed * signed) as u64 & 511
            ]
        );
    }
    assert_eq!(budget.used_bytes(), p.resources().plan_reservation_bytes);
}

#[test]
fn comparisons_return_arithmetic_bits_and_select_requires_provenance() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = builder(&[5], &budget);
    let x = b.input(0).unwrap();
    let yes = b.constant(5, 13).unwrap();
    let no = b.constant(5, 27).unwrap();
    assert_eq!(b.select(x, yes, no), Err(Error::Domain));
    assert_eq!(
        b.convert(x, conversions::Operation::BooleanToArithmetic, 5),
        Err(Error::Domain)
    );
    let slt = b.lt_signed(x, -3).unwrap();
    let ult = b.lt_unsigned(x, 19).unwrap();
    let selected = b.select(slt, yes, no).unwrap();
    let forged = b.add(slt, ult).unwrap();
    assert_eq!(b.select(forged, yes, no), Err(Error::Domain));
    let p = b.finish(&[slt, ult, selected]).unwrap();
    assert_eq!(p.resources().secret_steps, 5);
    for value in 0..32u64 {
        let pair = execute(&p, [&[29], &[value.wrapping_sub(29) & 31]]).unwrap();
        let signed = if value >= 16 {
            value as i64 - 32
        } else {
            value as i64
        };
        assert_eq!(
            reconstruct(&p, &pair),
            [
                u64::from(signed < -3),
                u64::from(value < 19),
                if signed < -3 { 13 } else { 27 }
            ]
        );
    }
}

#[test]
fn comparison_edges_include_one_bit_and_fifty_bit_native_rings() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    for bits in [1, 2, 7, 50] {
        let mut b = builder(&[bits], &budget);
        let x = b.input(0).unwrap();
        let minimum = -(1i64 << (bits - 1));
        let negative = b.lt_signed(x, 0).unwrap();
        let never_signed = b.lt_signed(x, minimum).unwrap();
        let never_unsigned = b.lt_unsigned(x, 0).unwrap();
        let always_unsigned = b.lt_unsigned(x, 1u64 << bits).unwrap();
        let p = b
            .finish(&[negative, never_signed, never_unsigned, always_unsigned])
            .unwrap();
        for value in [
            0,
            1,
            (1u64 << (bits - 1)) - 1,
            1u64 << (bits - 1),
            mask(bits),
        ] {
            let share = mask(bits) - 1;
            let pair = execute(&p, [&[share], &[value.wrapping_sub(share) & mask(bits)]]).unwrap();
            assert_eq!(
                reconstruct(&p, &pair),
                [u64::from(value >= 1u64 << (bits - 1)), 0, 0, 1]
            );
        }
    }
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn lookup_is_existing_zero_extended_table_and_composes() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = builder(&[4], &budget);
    let x = b.input(0).unwrap();
    let table = b.table(4, &[3, 15, 2, 11]).unwrap();
    let y = b.lookup(x, table).unwrap();
    let product = b.multiply(x, y).unwrap();
    let p = b.finish(&[y, product]).unwrap();
    for x in 0..16u64 {
        let pair = execute(&p, [&[12], &[x.wrapping_sub(12) & 15]]).unwrap();
        let y = [3, 15, 2, 11].get(x as usize).copied().unwrap_or(0);
        assert_eq!(reconstruct(&p, &pair), [y, (x * y) & 15]);
    }
}

#[test]
fn wrong_role_context_order_and_cancel_burn() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = builder(&[5], &budget);
    let x = b.input(0).unwrap();
    let y = b.multiply(x, x).unwrap();
    let z = b.multiply(y, x).unwrap();
    let p = b.finish(&[z]).unwrap();
    {
        let mut r = p.runtime(0, context(), &[12]).unwrap();
        let [a, wrong_role] = p.issue_step(0, context()).unwrap();
        drop(a);
        assert!(matches!(r.feed(wrong_role), Err(Error::Context)));
        assert!(r.is_consumed());
    }
    {
        let mut r = p.runtime(0, context(), &[12]).unwrap();
        let [wrong_pc, other] = p.issue_step(1, context()).unwrap();
        drop(other);
        assert!(matches!(r.feed(wrong_pc), Err(Error::Context)));
        assert!(r.is_consumed());
    }
    {
        let mut r = p.runtime(0, context(), &[12]).unwrap();
        let mut different = context();
        different.session[0] ^= 1;
        let [wrong_context, other] = p.issue_step(0, different).unwrap();
        drop(other);
        assert!(matches!(r.feed(wrong_context), Err(Error::Context)));
        assert!(r.is_consumed());
    }
    {
        let mut r = p.runtime(0, context(), &[12]).unwrap();
        assert!(matches!(r.advance(&[]), Err(Error::Context)));
        assert!(r.is_consumed());
    }
    {
        let mut r = p.runtime(0, context(), &[12]).unwrap();
        let [a, other] = p.issue_step(0, context()).unwrap();
        drop(other);
        let frame = r.feed(a).unwrap();
        assert!(matches!(r.poll(), Err(Error::Context)));
        assert!(r.is_consumed());
        drop(frame);
    }
    {
        let mut r = p.runtime(0, context(), &[12]).unwrap();
        r.cancel();
        assert!(matches!(r.poll(), Err(Error::Consumed)));
    }
    {
        let mut other = Builder::new([7; 32], b"different-plan", &[5], &budget).unwrap();
        let x = other.input(0).unwrap();
        let y = other.multiply(x, x).unwrap();
        let other = other.finish(&[y]).unwrap();
        let [wrong_plan, unused] = other.issue_step(0, context()).unwrap();
        drop(unused);
        let mut r = p.runtime(0, context(), &[12]).unwrap();
        assert!(matches!(r.feed(wrong_plan), Err(Error::Context)));
        assert!(r.is_consumed());
    }
    {
        let mut r = p.runtime(0, context(), &[12]).unwrap();
        assert!(matches!(r.poll(), Ok(Event::NeedMaterial { pc: 0 })));
        assert!(matches!(
            r.feed_result(Err(Error::Resource)),
            Err(Error::Resource)
        ));
        assert!(r.is_consumed());
        assert!(matches!(r.poll(), Err(Error::Consumed)));
    }
    assert_eq!(budget.used_bytes(), p.resources().plan_reservation_bytes);
}

fn assert_lookup_cost_delta(b: &mut Builder<'_>, table: usize) -> Value {
    let bits = b.tables[table].bits();
    let native = b.tables[table].resources(1).unwrap();
    let cost = NativeCost::lookup(native, bits).unwrap();
    assert_eq!(cost.peak, native.issuance_reservation_bytes);
    assert_eq!(cost.keys, native.dcf_keys_per_party);
    assert_eq!(cost.evaluations, native.dcf_evaluations_per_party);
    assert_eq!(cost.triples, 0);
    assert_eq!(cost.frames, 1);
    assert_eq!(cost.frame_bytes, native.peer_frame_bytes_per_party);
    assert_eq!(
        cost.private_bytes_total,
        2 * native.private_key_bytes_per_party
    );
    assert_eq!(
        cost.public_copy_bytes_total,
        native.public_table_bytes_per_party * 2
    );
    assert_eq!(
        cost.work,
        native.dcf_evaluations_per_party * usize::from(bits)
    );

    let before = b.resources;
    let instructions = b.code.len();
    let registers = b.registers.len();
    let output = b.lookup(0, table).unwrap();
    let after = b.resources;
    assert_eq!(b.code.len(), instructions + 1);
    assert_eq!(b.registers.len(), registers + 1);
    assert_eq!(after.secret_steps, before.secret_steps + 1);
    assert_eq!(after.dcf_keys_per_party, before.dcf_keys_per_party + cost.keys);
    assert_eq!(after.dcf_keys_total, before.dcf_keys_total + 2 * cost.keys);
    assert_eq!(
        after.dcf_evaluations_per_party,
        before.dcf_evaluations_per_party + cost.evaluations
    );
    assert_eq!(
        after.dcf_evaluations_total,
        before.dcf_evaluations_total + 2 * cost.evaluations
    );
    assert_eq!(after.triples_per_party, before.triples_per_party);
    assert_eq!(after.triples_total, before.triples_total);
    assert_eq!(after.frames_per_party, before.frames_per_party + 1);
    assert_eq!(after.frames_total, before.frames_total + 2);
    assert_eq!(
        after.frame_bytes_per_party,
        before.frame_bytes_per_party + cost.frame_bytes
    );
    assert_eq!(
        after.frame_bytes_total,
        before.frame_bytes_total + 2 * cost.frame_bytes
    );
    assert_eq!(
        after.private_material_bytes_total,
        before.private_material_bytes_total + cost.private_bytes_total
    );
    assert_eq!(
        after.public_table_copy_bytes_total,
        before.public_table_copy_bytes_total + cost.public_copy_bytes_total
    );
    assert_eq!(after.cumulative_work, before.cumulative_work + cost.work + 1);
    assert_eq!(
        after.largest_primitive_reservation_bytes,
        before.largest_primitive_reservation_bytes.max(cost.peak)
    );
    assert_eq!(
        after.retained_frame_overlap_bytes,
        before.retained_frame_overlap_bytes.max(2 * cost.frame_bytes)
    );
    assert_eq!(after.plan_reservation_bytes, before.plan_reservation_bytes);
    assert_eq!(
        after.public_table_reservation_bytes,
        before.public_table_reservation_bytes
    );
    output
}

#[test]
fn lookup_cost_matches_local_and_lowered_constructor_deltas() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    for bits in [1, 2, 8, 9, 17, 50] {
        for entries in [1, 255, 256, 257] {
            if entries as u64 > 1u64 << bits {
                continue;
            }
            for lowered in [false, true] {
                let mut b = builder(&[bits], &budget);
                let values = vec![1; entries];
                let table =
                    lookup::Table::new_zero_extended(bits, &values, b.source, &budget).unwrap();
                let table = if lowered {
                    table.with_shared_chunks().unwrap()
                } else {
                    table
                };
                let table = b.retain_table(TableOwner::Local(table)).unwrap();
                assert_lookup_cost_delta(&mut b, table);
                let smaller = b.table(bits, &[1]).unwrap();
                let output = assert_lookup_cost_delta(&mut b, smaller);
                let p = b.finish(&[output]).unwrap();
                assert_eq!(p.resources().instructions, 2);
                assert_eq!(p.resources().registers, 3);
                assert_eq!(p.resources().secret_steps, 2);
            }
        }
    }
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn lookup_cost_matches_cached_lowered_constructor_deltas() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let cache = cache::SourceTableCache::new(
        [9; 32],
        cache::Limits {
            max_entries: 1,
            max_retained_bytes: MAX_PLAN_BYTES,
        },
        &budget,
    )
    .unwrap();
    let mut b = builder(&[50], &budget);
    let table = b.source_table(&cache, cache::Kind::Exp0).unwrap();
    assert_lookup_cost_delta(&mut b, table);
    let cached = b.source_table(&cache, cache::Kind::Exp0).unwrap();
    let output = assert_lookup_cost_delta(&mut b, cached);
    let p = b.finish(&[output]).unwrap();
    assert_eq!(p.resources().instructions, 2);
    assert_eq!(p.resources().registers, 3);
    assert_eq!(p.resources().secret_steps, 2);
}

#[test]
fn lookup_cost_checks_each_product_before_charging() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let table = lookup::Table::new_zero_extended(2, &[1], [7; 32], &budget).unwrap();
    let native = table.resources(1).unwrap();
    for resources in [
        lookup::Resources {
            private_key_bytes_per_party: usize::MAX / 2 + 1,
            ..native
        },
        lookup::Resources {
            public_table_bytes_per_party: usize::MAX / 2 + 1,
            ..native
        },
        lookup::Resources {
            dcf_evaluations_per_party: usize::MAX / 2 + 1,
            ..native
        },
        // Public copy overflow must still precede work calculation.
        lookup::Resources {
            public_table_bytes_per_party: usize::MAX,
            dcf_evaluations_per_party: usize::MAX,
            ..native
        },
    ] {
        assert!(matches!(
            NativeCost::lookup(resources, 2),
            Err(Error::Resource)
        ));
    }
}

#[test]
fn lookup_rejection_preserves_precedence_and_charge_counters() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = builder(&[8], &budget);
    let table = b.table(8, &[1]).unwrap();
    let wrong_width = b.table(9, &[1]).unwrap();
    let native = b.tables[table].resources(1).unwrap();
    let work = NativeCost::lookup(native, 8).unwrap().work;
    let initial = b.resources;
    for resources in [
        Resources {
            cumulative_work: MAX_WORK - work,
            ..initial
        },
        Resources {
            cumulative_work: usize::MAX,
            ..initial
        },
        Resources {
            secret_steps: usize::MAX,
            ..initial
        },
        Resources {
            public_table_copy_bytes_total: usize::MAX,
            ..initial
        },
        Resources {
            frame_bytes_total: usize::MAX,
            ..initial
        },
    ] {
        b.resources = resources;
        let before = format!("{:?}", b.resources);
        assert_eq!(b.lookup(usize::MAX, table), Err(Error::Domain));
        assert_eq!(b.lookup(0, usize::MAX), Err(Error::Domain));
        assert_eq!(b.lookup(0, wrong_width), Err(Error::Domain));
        assert_eq!(b.lookup(0, table), Err(Error::Resource));
        assert_eq!(format!("{:?}", b.resources), before);
        assert!(b.code.is_empty());
        assert_eq!(b.registers.len(), 1);
    }
    // Charge admits native work at MAX_WORK - 1; push adds its own unit.
    b.resources = Resources {
        cumulative_work: MAX_WORK - work - 1,
        ..initial
    };
    assert_eq!(b.lookup(0, table), Ok(1));
    assert_eq!(b.resources.cumulative_work, MAX_WORK);

    b.resources = initial;
    b.registers[0].domain = Domain::Xor;
    assert_eq!(b.lookup(0, table), Err(Error::Domain));
    b.code.resize(MAX_INSTRUCTIONS, Instruction::Constant(0));
    assert_eq!(b.lookup(usize::MAX, usize::MAX), Err(Error::Resource));
    assert_eq!(b.lookup(0, table), Err(Error::Resource));
}

#[test]
fn replay_and_failed_peer_frame_burn_without_refunding_live_frame() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = builder(&[5], &budget);
    let x = b.input(0).unwrap();
    let y = b.multiply(x, x).unwrap();
    let z = b.multiply(x, y).unwrap();
    let p = b.finish(&[z]).unwrap();
    let mut a = p.runtime(0, context(), &[3]).unwrap();
    let mut b = p.runtime(1, context(), &[4]).unwrap();
    let [ma, mb] = p.issue_step(0, context()).unwrap();
    let Event::Frame(fa) = a.feed(ma).unwrap() else {
        panic!()
    };
    let Event::Frame(fb) = b.feed(mb).unwrap() else {
        panic!()
    };
    assert!(matches!(
        a.advance(fb.as_bytes()),
        Ok(Event::NeedMaterial { pc: 1 })
    ));
    assert!(matches!(
        b.advance(fa.as_bytes()),
        Ok(Event::NeedMaterial { pc: 1 })
    ));
    let [ma, mb] = p.issue_step(1, context()).unwrap();
    let fresh_a = a.feed(ma).unwrap();
    let fresh_b = b.feed(mb).unwrap();
    assert!(matches!(a.advance(fb.as_bytes()), Err(Error::Context)));
    assert!(a.is_consumed());
    assert!(matches!(b.advance(&[0; 9]), Err(Error::Context)));
    assert!(b.is_consumed());
    drop((a, b, fresh_a, fresh_b));
    assert_eq!(
        budget.used_bytes(),
        p.resources().plan_reservation_bytes + fa.as_bytes().len() + fb.as_bytes().len()
    );
    let bytes = fa.as_bytes().len() + fb.as_bytes().len();
    drop(p);
    assert_eq!(budget.used_bytes(), bytes);
    drop((fa, fb));
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn complete_envelope_preflights_exact_budget_one_byte_short_and_live_headroom() {
    fn build(budget: &Budget) -> Result<Plan<'_>, Error> {
        let mut b = Builder::new([7; 32], b"exact-admission", &[5], budget)?;
        let x = b.input(0)?;
        let y = b.multiply(x, x)?;
        b.finish(&[y])
    }
    let large = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let p = build(&large).unwrap();
    let exact = p.resources().combined_reservation_bytes;
    drop(p);
    assert_eq!(large.used_bytes(), 0);
    let budget = Budget::new(exact).unwrap();
    let p = build(&budget).unwrap();
    let output = execute(&p, [&[2], &[3]]).unwrap();
    assert_eq!(reconstruct(&p, &output), [25]);
    drop((p, output));
    assert_eq!(budget.used_bytes(), 0);
    let short = Budget::new(exact - 1).unwrap();
    assert!(matches!(build(&short), Err(Error::Resource)));
    assert_eq!(short.used_bytes(), 0);
    let occupied = budget.reserve(1).unwrap();
    assert!(matches!(build(&budget), Err(Error::Resource)));
    assert_eq!(budget.used_bytes(), 1);
    drop(occupied);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn exact_envelope_prices_previous_frames_while_issuing_next_primitive() {
    fn build(budget: &Budget) -> Plan<'_> {
        let mut b = builder(&[5], budget);
        let x = b.input(0).unwrap();
        let square = b.multiply(x, x).unwrap();
        let cube = b.multiply(square, x).unwrap();
        b.finish(&[cube]).unwrap()
    }
    let large = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let p = build(&large);
    let exact = p.resources().combined_reservation_bytes;
    drop(p);
    let budget = Budget::new(exact).unwrap();
    let p = build(&budget);
    let mut a = p.runtime(0, context(), &[3]).unwrap();
    let mut b = p.runtime(1, context(), &[4]).unwrap();
    let [ma, mb] = p.issue_step(0, context()).unwrap();
    let Event::Frame(old_a) = a.feed(ma).unwrap() else {
        panic!()
    };
    let Event::Frame(old_b) = b.feed(mb).unwrap() else {
        panic!()
    };
    assert!(matches!(
        a.advance(old_b.as_bytes()),
        Ok(Event::NeedMaterial { pc: 1 })
    ));
    assert!(matches!(
        b.advance(old_a.as_bytes()),
        Ok(Event::NeedMaterial { pc: 1 })
    ));
    // Both previous exports remain live throughout fresh dealer issuance.
    let [ma, mb] = p.issue_step(1, context()).unwrap();
    let Event::Frame(next_a) = a.feed(ma).unwrap() else {
        panic!()
    };
    let Event::Frame(next_b) = b.feed(mb).unwrap() else {
        panic!()
    };
    let Event::Output(oa) = a.advance(next_b.as_bytes()).unwrap() else {
        panic!()
    };
    let Event::Output(ob) = b.advance(next_a.as_bytes()).unwrap() else {
        panic!()
    };
    let out = [oa, ob];
    assert_eq!(reconstruct(&p, &out), [23]);
    drop((a, b, next_a, next_b));
    let old_bytes = old_a.as_bytes().len() + old_b.as_bytes().len();
    drop(p);
    assert_eq!(budget.used_bytes(), old_bytes + 16);
    drop((old_a, old_b));
    assert_eq!(budget.used_bytes(), 16);
    drop(out);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn native_receipt_conserves_private_material_keys_triples_and_actual_frames() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = builder(&[5], &budget);
    let x = b.input(0).unwrap();
    let bit = b.lt_signed(x, 0).unwrap();
    let zero = b.constant(5, 0).unwrap();
    let selected = b.select(bit, zero, x).unwrap();
    let narrowed = b
        .convert(
            selected,
            conversions::Operation::Tr {
                shift: 1,
                range: conversions::SignedRange::full_ring(5).unwrap(),
            },
            4,
        )
        .unwrap();
    let extended = b
        .convert(narrowed, conversions::Operation::ZeroExtend, 5)
        .unwrap();
    let table = b.table(5, &[2, 3, 5, 7, 11, 13]).unwrap();
    let looked = b.lookup(extended, table).unwrap();
    let product = b.multiply(looked, looked).unwrap();
    let p = b.finish(&[product]).unwrap();
    let (outputs, frames, bytes) = execute_counted(&p, [&[18], &[21]]).unwrap();
    let receipt = p.resources();
    assert_eq!(receipt.frames_total, frames);
    assert_eq!(receipt.frame_bytes_total, bytes);
    let (mut private, mut keys, mut evaluations, mut triples) = (0, 0, 0, 0);
    for (pc, &instruction) in p.code.iter().enumerate() {
        match instruction {
            Instruction::Predicate(value, signed, threshold) => {
                let d = Descriptor::simple_comparison(p.registers[value].bits, signed, threshold)
                    .unwrap();
                let r = predicates::resources(&d).unwrap();
                // Count actual private Bit immediates through dealer handoff,
                // independently of the schedule's structural count formula.
                let compiled = d.compile(7).unwrap();
                let bit_words = compiled
                    .with_dealer_handoff(|h| {
                        Ok(h.boolean_program
                            .iter()
                            .filter(|i| i.opcode() == crate::fusefss::Opcode::Bit)
                            .count())
                    })
                    .unwrap();
                let key = crate::compact_dcf::RingComparison::resources(d.word().bits, 1).unwrap();
                private += 2
                    * (r.dcf_keys_per_party * key.encoded_key_bytes
                        + 8
                        + 8 * bit_words
                        + r.triples_per_party * crate::shared_wide_product::ring::TRIPLE_BYTES);
                keys += 2 * r.dcf_keys_per_party;
                evaluations += 2 * r.dcf_evaluations_per_party;
                triples += 2 * r.triples_per_party;
            }
            Instruction::Convert(..) | Instruction::Multiply(..) | Instruction::Select(..) => {
                let r = conversions::resources(p.conversion_spec(pc).unwrap()).unwrap();
                private += r.private_material_bytes_total;
                keys += 2 * r.dcf_keys_per_party;
                evaluations += 2 * r.dcf_evaluations_per_party;
                triples += 2 * r.triples;
            }
            Instruction::Lookup(_, table) => {
                let r = p.tables[table].resources(1).unwrap();
                private += 2 * r.private_key_bytes_per_party;
                keys += 2 * r.dcf_keys_per_party;
                evaluations += 2 * r.dcf_evaluations_per_party;
            }
            _ => {}
        }
    }
    assert_eq!(receipt.private_material_bytes_total, private);
    assert_eq!(receipt.dcf_keys_total, keys);
    assert_eq!(receipt.dcf_evaluations_total, evaluations);
    assert_eq!(receipt.triples_total, triples);
    assert_eq!(receipt.frames_total, 2 * receipt.frames_per_party);
    assert_eq!(receipt.frame_bytes_total, 2 * receipt.frame_bytes_per_party);
    assert!(receipt.public_table_reservation_bytes > 0);
    drop((p, outputs));
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn fallible_allocation_paths_and_failed_feed_burn() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    budget.fail_after.store(0, Ordering::SeqCst);
    assert!(matches!(
        Builder::new([7; 32], b"contract", &[5], &budget),
        Err(Error::Allocation)
    ));
    assert_eq!(budget.used_bytes(), 0);
    budget.fail_after.store(-1, Ordering::SeqCst);
    let mut b = builder(&[5], &budget);
    let x = b.input(0).unwrap();
    let y = b.multiply(x, x).unwrap();
    let p = b.finish(&[y]).unwrap();
    let base = budget.used_bytes();
    for fail in 0..24 {
        budget.fail_after.store(fail, Ordering::SeqCst);
        let output = execute(&p, [&[2], &[3]]);
        if let Err(error) = &output {
            assert_eq!(*error, Error::Allocation);
        }
        drop(output);
        assert_eq!(budget.used_bytes(), base);
    }
    budget.fail_after.store(-1, Ordering::SeqCst);
    let mut r = p.runtime(0, context(), &[1]).unwrap();
    let [material, other] = p.issue_step(0, context()).unwrap();
    drop(other);
    budget.fail_after.store(0, Ordering::SeqCst);
    assert!(matches!(r.feed(material), Err(Error::Allocation)));
    assert!(r.is_consumed());
    drop(r);
    assert_eq!(budget.used_bytes(), base);
}

#[test]
fn allocation_failures_across_predicate_b2a_lookup_and_exports_refund() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let mut b = builder(&[4], &budget);
    let x = b.input(0).unwrap();
    let bit = b.lt_signed(x, 0).unwrap();
    let zero = b.constant(4, 0).unwrap();
    let index = b.select(bit, zero, x).unwrap();
    let table = b.table(4, &[2, 3, 5, 7]).unwrap();
    let value = b.lookup(index, table).unwrap();
    let p = b.finish(&[value]).unwrap();
    let base = budget.used_bytes();
    let mut succeeded = false;
    for fail in 0..100 {
        budget.fail_after.store(fail, Ordering::SeqCst);
        let output = execute(&p, [&[11], &[8]]);
        if let Err(error) = &output {
            assert_eq!(*error, Error::Allocation);
        }
        succeeded |= output.is_ok();
        drop(output);
        assert_eq!(budget.used_bytes(), base);
    }
    assert!(succeeded);
    budget.fail_after.store(-1, Ordering::SeqCst);
    drop(p);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn public_admission_digest_and_schedule_caps() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    assert!(matches!(
        Builder::new([1; 32], b"x", &[51], &budget),
        Err(Error::Domain)
    ));
    let mut b = builder(&[50], &budget);
    let x = b.input(0).unwrap();
    assert_eq!(b.lt_unsigned(x, (1u64 << 50) + 1), Err(Error::Domain));
    assert_eq!(b.lt_signed(x, 1i64 << 49), Err(Error::Domain));
    let p = b.finish(&[x]).unwrap();
    assert!(p.runtime(0, context(), &[1 << 50]).is_err());
    assert!(p.runtime(2, context(), &[0]).is_err());
    let mut b = builder(&[50], &budget);
    let x = b.input(0).unwrap();
    let y = b.narrow(x, 49).unwrap();
    let q = b.finish(&[y]).unwrap();
    assert_ne!(p.digest(), q.digest());
    drop((p, q));
    let mut b = builder(&[], &budget);
    for _ in 0..MAX_INSTRUCTIONS {
        b.constant(1, 0).unwrap();
    }
    assert_eq!(b.constant(1, 0), Err(Error::Resource));
    let p = b.finish(&[0]).unwrap();
    assert_eq!(p.resources().instructions, MAX_INSTRUCTIONS);
    assert!(p.resources().combined_reservation_bytes <= MAX_ALLOCATION_BYTES);
    drop(p);
    assert_eq!(budget.used_bytes(), 0);
}
