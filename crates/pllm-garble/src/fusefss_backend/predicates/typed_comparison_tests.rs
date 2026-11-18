use super::*;
use std::sync::atomic::Ordering;

fn provenance() -> Provenance {
    Provenance { source_digest: [71; 32], profile_digest: [72; 32] }
}
fn context() -> Context {
    Context { plan: [73; 32], session: [74; 32], operation: [75; 32], first_tensor_index: 9 }
}
fn spec(bits: u8, signed: bool, threshold: i64) -> Spec {
    Spec { input_bits: bits, signed, threshold }
}
fn forced(s: Spec, gamma: u64, split: u64, budget: &Budget) -> [Party<'_>; 2] {
    let mut first = true;
    issue_with(s, provenance(), context(), budget, |bytes| {
        if first {
            assert_eq!(bytes.len(), 16);
            bytes[..8].copy_from_slice(&gamma.to_le_bytes());
            bytes[8..].copy_from_slice(&split.to_le_bytes());
            first = false;
            Ok(())
        } else {
            getrandom::fill(bytes).map_err(|_| PrimitiveError::Randomness)
        }
    }).unwrap()
}
fn execute(mut parties: [Party<'_>; 2], x: u64, share: u64) -> [Output<'_>; 2] {
    let mask = (1u64 << parties[0].spec.input_bits) - 1;
    let [a, b] = &mut parties;
    let af = a.start(share).unwrap();
    let bf = b.start(x.wrapping_sub(share) & mask).unwrap();
    assert_eq!(af.as_bytes().len(), 88);
    assert_eq!(bf.as_bytes().len(), 88);
    let ao = a.finish(bf.as_bytes()).unwrap();
    let bo = b.finish(af.as_bytes()).unwrap();
    assert!(a.is_consumed() && b.is_consumed());
    assert!(matches!(a.start(0), Err(Error::Consumed)));
    assert!(matches!(b.finish(af.as_bytes()), Err(Error::Consumed)));
    [ao, bo]
}
fn check(outputs: &[Output<'_>; 2], expected: bool) {
    assert_eq!(outputs[0].shares().len(), 1);
    assert_eq!(outputs[1].shares().len(), 1);
    assert!(outputs.iter().all(|o| o.shares()[0] <= 1));
    assert_eq!((outputs[0].shares()[0] + outputs[1].shares()[0]) & 1, u64::from(expected));
}
fn checksum(bytes: &mut [u8]) {
    let end = bytes.len() - 32;
    let digest = Sha256::digest(&bytes[..end]);
    bytes[end..].copy_from_slice(&digest);
}
fn packet(s: Spec, budget: &Budget) -> Material<'_> {
    let [a, b] = issue(s, provenance(), context(), budget).unwrap();
    drop(b);
    a.export_material().unwrap()
}

#[test]
fn typed_comparison_v1_signed_unsigned_boundaries() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    for bits in 1..=4 {
        let n = 1i64 << bits;
        for signed in [false, true] {
            let low = if signed { -n / 2 } else { 0 };
            let high = if signed { n / 2 } else { n };
            for threshold in low..=high {
                let s = spec(bits, signed, threshold);
                for x in 0..n as u64 {
                    let value = if signed && x >= (n / 2) as u64 { x as i64 - n } else { x as i64 };
                    for gamma in [0, n as u64 - 1] {
                        let outputs = execute(forced(s, gamma, n as u64 - 1, &budget),
                            x, (x * 7 + 3) & (n as u64 - 1));
                        check(&outputs, value < threshold);
                        drop(outputs);
                        assert_eq!(budget.used_bytes(), 0);
                    }
                }
            }
        }
    }
    let n = 1i64 << 50;
    for signed in [false, true] {
        let thresholds = if signed { [-n / 2, -1, 0, 1, n / 2 - 1, n / 2] }
            else { [0, 1, n / 2 - 1, n / 2, n - 1, n] };
        for threshold in thresholds {
            let s = spec(50, signed, threshold);
            for x in [0, 1, n as u64 / 2 - 1, n as u64 / 2, n as u64 - 2, n as u64 - 1] {
                let value = if signed && x >= n as u64 / 2 { x as i64 - n } else { x as i64 };
                let outputs = execute(forced(s, n as u64 - 1, 0, &budget), x, n as u64 - 1);
                check(&outputs, value < threshold);
            }
        }
    }
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn typed_comparison_v1_wire_exact_body_and_legacy_kind_rejection() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let s = spec(50, true, 0);
    let r = resources(s).unwrap();
    assert_eq!(r.key.encoded_key_bytes, 1324);
    assert_eq!(r.body_bytes, 1332);
    assert_eq!(r.packet_bytes, 1452);
    assert_eq!((r.frame_bytes, r.output_bytes), (88, 8));
    let material = packet(s, &budget);
    let bytes = material.as_bytes();
    assert_eq!(bytes.len(), 1452);
    assert_eq!(&bytes[..8], b"PLLMFW01");
    assert_eq!(&bytes[8..16], &[6, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(&bytes[16..48], &s.binding(provenance(), context()).unwrap());
    assert_eq!(&bytes[80..88], &1332u64.to_le_bytes());
    let mut reader = wire::open(&material.packet, 6, 0,
        s.binding(provenance(), context()).unwrap(), material.nonce(), 1332).unwrap();
    reader.word(50).unwrap();
    compact_dcf::RingComparison::validate_material(reader.take(1324).unwrap(), 50, 1).unwrap();
    reader.finish().unwrap();
    for kind in [4, 5] {
        // Both directions reject the namespace; no legacy routing is modified.
        assert!(wire::open(&material.packet, kind, 0,
            s.binding(provenance(), context()).unwrap(), material.nonce(), 1332).is_err());
    }
    // Bad scalar output word/control, noncanonical mask, all envelope reserved
    // bytes, legacy kinds, role, body length, checksum, truncation and extension.
    for damage in 0..17 {
        let mut bytes = material.as_bytes().to_vec();
        match damage {
            0 | 1 => bytes[8] = 4 + damage as u8,
            2 => bytes[9] = 1,
            3..=8 => bytes[10 + damage - 3] = 1,
            9 => bytes[88..96].copy_from_slice(&(1u64 << 50).to_le_bytes()),
            10 => bytes[112..120].copy_from_slice(&2u64.to_le_bytes()), // final scalar
            11 => bytes[136..144].copy_from_slice(&2u64.to_le_bytes()), // correction scalar
            12 => bytes[144] = 2, // correction control
            13 => bytes[80] ^= 1,
            14 => { bytes.pop(); },
            15 => bytes.push(0),
            _ => bytes[16] ^= 1,
        }
        checksum(&mut bytes); // Even valid checksum cannot authorize bad fields.
        let bad = Material::from_bytes(&bytes, &budget).unwrap();
        let mut guard = wire::ImportGuard::new(1, &budget).unwrap();
        budget.fail_after.store(0, Ordering::SeqCst);
        assert!(matches!(Party::import_material(s, provenance(), context(), 0,
            material.nonce(), bad, &mut guard, &budget), Err(Error::Context)));
        budget.fail_after.store(-1, Ordering::SeqCst);
    }
    let mut corrupt = material.as_bytes().to_vec();
    corrupt[96] ^= 1; // No checksum repair: corruption detection only.
    let mut guard = wire::ImportGuard::new(1, &budget).unwrap();
    assert!(Party::import_material(s, provenance(), context(), 0, material.nonce(),
        Material::from_bytes(&corrupt, &budget).unwrap(), &mut guard, &budget).is_err());
    drop(guard);
    let mut guard = wire::ImportGuard::new(2, &budget).unwrap();
    let nonce = material.nonce();
    let imported = Party::import_material(s, provenance(), context(), 0, nonce,
        material, &mut guard, &budget).unwrap();
    assert_eq!(imported.resources(), r);
    drop((imported, guard));
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn typed_comparison_v1_context_role_nonce_and_failed_import_burn() {
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    let s = spec(5, false, 7);
    for change in 0..10 {
        let material = packet(s, &budget);
        let copy = Material::from_bytes(material.as_bytes(), &budget).unwrap();
        let nonce = material.nonce();
        let mut c = context();
        let mut p = provenance();
        let mut altered = s;
        let mut role = 0;
        let mut wrong_nonce = nonce;
        match change {
            0 => c.plan[0] ^= 1,
            1 => c.session[0] ^= 1,
            2 => c.operation[0] ^= 1,
            3 => c.first_tensor_index += 1,
            4 => p.source_digest[0] ^= 1,
            5 => p.profile_digest[0] ^= 1,
            6 => altered.threshold += 1,
            7 => altered.signed = true,
            8 => role = 1,
            _ => wrong_nonce[0] ^= 1,
        }
        let mut guard = wire::ImportGuard::new(2, &budget).unwrap();
        assert!(matches!(Party::import_material(altered, p, c, role, wrong_nonce,
            material, &mut guard, &budget), Err(Error::Context)));
        // Exactly the attempted role/nonce is burnt, regardless of other fields.
        assert!(matches!(Party::import_material(s, provenance(), context(), role, wrong_nonce,
            copy, &mut guard, &budget), Err(Error::Consumed)));
    }
    let material = packet(s, &budget);
    let copy = Material::from_bytes(material.as_bytes(), &budget).unwrap();
    let nonce = material.nonce();
    let mut guard = wire::ImportGuard::new(1, &budget).unwrap();
    assert!(matches!(Party::import_material(s, provenance(), context(), 2, nonce,
        copy, &mut guard, &budget), Err(Error::Domain)));
    let imported = Party::import_material(s, provenance(), context(), 0, nonce,
        material, &mut guard, &budget).unwrap();
    drop((imported, guard));
    // Invalid spec/index still burns a valid recipient claim before validation.
    for bad_index in [false, true] {
        let material = packet(s, &budget);
        let copy = Material::from_bytes(material.as_bytes(), &budget).unwrap();
        let nonce = material.nonce();
        let mut bad_spec = s;
        let mut bad_context = context();
        if bad_index { bad_context.first_tensor_index = u64::MAX; }
        else { bad_spec.input_bits = 0; }
        let mut guard = wire::ImportGuard::new(1, &budget).unwrap();
        assert!(matches!(Party::import_material(bad_spec, provenance(), bad_context, 0, nonce,
            material, &mut guard, &budget), Err(Error::Domain)));
        assert!(matches!(Party::import_material(s, provenance(), context(), 0, nonce,
            copy, &mut guard, &budget), Err(Error::Consumed)));
    }
    // Every fixed peer header byte is checked, including role/output/reserved/
    // lane count. Bad opening and bad length also consume state before failure.
    for damage in 0..82 {
        let [mut a, mut b] = issue(s, provenance(), context(), &budget).unwrap();
        let af = a.start(0).unwrap();
        let bf = b.start(0).unwrap();
        let mut bytes = bf.as_bytes().to_vec();
        if damage < 80 { bytes[damage] ^= 1; }
        else if damage == 80 { bytes[80..88].copy_from_slice(&32u64.to_le_bytes()); }
        else { bytes.pop(); }
        assert!(matches!(a.finish(&bytes), Err(Error::Context)));
        assert!(a.is_consumed());
        assert!(matches!(a.finish(bf.as_bytes()), Err(Error::Consumed)));
        drop((a, b, af, bf));
    }
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn typed_comparison_v1_allocation_failpoints_retire_partial_owners() {
    use crate::shared_affine_lookup_reference::joint_basis_test_hooks as hooks;
    use crate::shared_allocation::OwnedBudget;
    let s = spec(5, false, 7);
    let r = resources(s).unwrap();
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    for bad in [spec(0, false, 0), spec(51, false, 0), spec(5, false, -1),
        spec(5, false, 33), spec(5, true, -17), spec(5, true, 17)] {
        let mut calls = 0;
        assert!(matches!(issue_with(bad, provenance(), context(), &budget, |_| {
            calls += 1; Err(PrimitiveError::Randomness)
        }), Err(Error::Domain)));
        assert_eq!(calls, 0);
        assert_eq!(budget.used_bytes(), 0);
    }
    let mut overflow = context();
    overflow.first_tensor_index = u64::MAX;
    assert!(matches!(issue_with(s, provenance(), overflow, &budget,
        |_| panic!("entropy before valid index")), Err(Error::Domain)));
    let short = Budget::new(r.combined_reservation_bytes - 1).unwrap();
    assert!(matches!(issue_with(s, provenance(), context(), &short,
        |_| panic!("entropy before admission")), Err(Error::Resource)));
    for fail in 0..6 {
        budget.fail_after.store(fail, Ordering::SeqCst);
        assert!(matches!(issue_with(s, provenance(), context(), &budget,
            |_| panic!("entropy before all allocation permissions")), Err(Error::Allocation)));
        assert_eq!(budget.used_bytes(), 0);
    }
    budget.fail_after.store(-1, Ordering::SeqCst);
    // Actual compact first/second reserve failure, not fake capacity injection.
    // Then setup, each root, and nonce failures. Once keys exist, destructor
    // ENTRY sees full original
    // reservation, never a completed physical-erasure/deallocation assertion.
    for failure in 0..6 {
        let owned = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let base = owned.budget().used_bytes();
        let (identity, _) = owned.budget().test_snapshot();
        let guard = hooks::install(hooks::Config {
            counter: owned.test_counter_weak(), expected_identity: identity,
            expected_charge: base + r.combined_reservation_bytes,
            expected_updates: owned.budget().test_accounting_updates() + 1,
            fault: match failure {
                0 | 1 => Some(hooks::Fault {
                    kind: hooks::Kind::DcfReserve, ordinal: failure, prefix: 0, unwind: false,
                }),
                3 | 4 => Some(hooks::Fault {
                    kind: hooks::Kind::DcfEntropy, ordinal: failure - 3, prefix: 7, unwind: false,
                }),
                _ => None,
            },
        });
        let mut setup = 0;
        let result = issue_with(s, provenance(), context(), owned.budget(), |bytes| {
            setup += 1;
            if setup == 1 {
                assert_eq!(bytes.len(), 16);
                let snapshot = guard.snapshot();
                hooks::assert_valid(&snapshot);
                assert_eq!(snapshot.len, 4); // Both actual reserves/capacities.
                if failure == 2 {
                    bytes[..7].fill(0xa5);
                    Err(PrimitiveError::Randomness)
                } else { bytes.fill(0); Ok(()) }
            } else { Err(PrimitiveError::Randomness) }
        });
        if failure < 2 { assert!(matches!(result, Err(Error::Resource))); assert_eq!(setup, 0); }
        else {
            assert!(matches!(result, Err(Error::Randomness)));
            assert_eq!(setup, if failure == 5 { 2 } else { 1 });
        }
        let snapshot = guard.snapshot();
        hooks::assert_valid(&snapshot);
        let count = |kind| snapshot.records[..snapshot.len].iter().flatten()
            .filter(|record| record.event.kind == kind).count();
        assert_eq!(count(hooks::Kind::DcfCapacity), failure.min(2));
        assert_eq!(count(hooks::Kind::DcfEntropy), match failure { 0..=2 => 0, 3 => 1, _ => 2 });
        assert_eq!(count(hooks::Kind::KeyDrop), if failure == 5 { 2 } else { 0 });
        assert_eq!(count(hooks::Kind::CorrectionDrop), if failure == 5 { 10 } else { 0 });
        if failure == 3 { assert_eq!(snapshot.consumed, [0, 7, 0, 0, 0]); }
        if failure == 4 { assert_eq!(snapshot.consumed, [0, 16, 7, 0, 0]); }
        assert_eq!(owned.budget().used_bytes(), base);
        // Empty first Vec has no Correction destructor on second reserve error;
        // capacity observation does not prove its physical backing retirement.
    }
    for fail in 0..3 {
        let material = packet(s, &budget);
        let nonce = material.nonce();
        let copy = Material::from_bytes(material.as_bytes(), &budget).unwrap();
        let mut guard = wire::ImportGuard::new(1, &budget).unwrap();
        let retained = budget.used_bytes() - r.packet_bytes - size_of::<Material<'_>>();
        budget.fail_after.store(fail, Ordering::SeqCst);
        assert!(matches!(Party::import_material(s, provenance(), context(), 0, nonce,
            material, &mut guard, &budget), Err(Error::Allocation)));
        assert_eq!(budget.used_bytes(), retained);
        budget.fail_after.store(-1, Ordering::SeqCst);
        assert!(matches!(Party::import_material(s, provenance(), context(), 0, nonce,
            copy, &mut guard, &budget), Err(Error::Consumed)));
    }
    // Retained packet prevents import from spending its charge on decoded key.
    let source = packet(s, &budget);
    let nonce = source.nonce();
    let tight_limit = r.import_with_packet_bytes + 33 - 1;
    let tight = Budget::new(tight_limit).unwrap();
    let copy = Material::from_bytes(source.as_bytes(), &tight).unwrap();
    let mut guard = wire::ImportGuard::new(1, &tight).unwrap();
    assert!(matches!(Party::import_material(s, provenance(), context(), 0, nonce,
        copy, &mut guard, &tight), Err(Error::Resource)));
    assert_eq!(tight.used_bytes(), 33);
    drop((guard, source));
    // Export failpoint drops old private owner before Party reservation refund.
    let [a, b] = issue(s, provenance(), context(), &budget).unwrap();
    drop(b);
    budget.fail_after.store(0, Ordering::SeqCst);
    assert!(matches!(a.export_material(), Err(Error::Allocation)));
    budget.fail_after.store(-1, Ordering::SeqCst);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn typed_comparison_v1_no_online_allocation_and_output_retirement() {
    let s = spec(50, true, 0);
    let r = resources(s).unwrap();
    let i = r.inventory;
    assert_eq!(i.party, size_of::<Party<'_>>());
    assert_eq!(i.state, size_of::<State>());
    assert_eq!(i.secret, size_of::<Secret>());
    assert_eq!(i.work, size_of::<Work>());
    assert_eq!(r.work, WorkReport { keys_per_party: 1, evaluations_per_party: 2,
        levels_per_party: 100, triples_per_party: 0, openings_per_party: 1 });
    assert_eq!(r.party_reservation_bytes, i.party + r.key.key_capacity_bytes
        + r.frame_reservation_bytes + r.output_reservation_bytes
        + r.transition_staging_bytes + r.evaluation_scratch_bytes);
    assert_eq!(r.combined_reservation_bytes, 2 * r.party_reservation_bytes
        + r.key.issuance_scratch_bytes + r.issuance_staging_bytes
        + r.transport_scratch_bytes + 2 * r.export_overlap_bytes);
    assert_eq!(r.import_with_packet_bytes, r.import_reservation_bytes + r.packet_bytes + i.material);
    let budget = Budget::new(r.combined_reservation_bytes).unwrap();
    for imported in [false, true] {
        let parties = issue(s, provenance(), context(), &budget).unwrap();
        let [mut a, mut b] = if imported {
            let [a, b] = parties;
            let pa = a.export_material().unwrap();
            let pb = b.export_material().unwrap();
            let mut guard = wire::ImportGuard::new(2, &budget).unwrap();
            let nonce = pa.nonce();
            [Party::import_material(s, provenance(), context(), 0, nonce,
                pa, &mut guard, &budget).unwrap(),
             Party::import_material(s, provenance(), context(), 1, nonce,
                pb, &mut guard, &budget).unwrap()]
        } else { parties };
        assert_eq!(budget.used_bytes(), 2 * r.party_reservation_bytes);
        for p in [&a, &b] {
            let State::Ready(secret, work) = p.state.as_ref().unwrap() else { panic!() };
            assert_eq!(work.frame.capacity(), 88);
            assert_eq!(work.output.capacity(), 1);
            assert!(secret.key.allocation().key_capacity_bytes <= r.key.key_capacity_bytes);
        }
        budget.fail_after.store(0, Ordering::SeqCst);
        let af = a.start((1u64 << 50) - 1).unwrap();
        let bf = b.start(0).unwrap();
        assert_eq!(&af.as_bytes()[72..80], &[50, 1, 0, 0, 1, 0, 0, 0]);
        let ao = a.finish(bf.as_bytes()).unwrap();
        let bo = b.finish(af.as_bytes()).unwrap();
        assert_eq!((ao.shares()[0] + bo.shares()[0]) & 1, 1);
        assert!(a.is_consumed() && b.is_consumed());
        drop((a, b));
        assert_eq!(budget.used_bytes(), 2 * (r.frame_reservation_bytes + r.output_reservation_bytes));
        drop((ao, bo));
        assert_eq!(budget.used_bytes(), 2 * r.frame_reservation_bytes);
        drop((af, bf));
        assert_eq!(budget.used_bytes(), 0);
        budget.fail_after.store(-1, Ordering::SeqCst);
    }
    for failure in 0..4 {
        let [mut a, mut b] = issue(s, provenance(), context(), &budget).unwrap();
        match failure {
            0 => { assert!(matches!(a.start(1u64 << 50), Err(Error::Domain))); },
            1 => { assert!(matches!(a.finish(&[]), Err(Error::Context))); },
            2 => { let frame = a.start(0).unwrap();
                assert!(matches!(a.start(0), Err(Error::Context))); drop(frame); },
            _ => a.cancel(),
        }
        assert!(a.is_consumed());
        assert!(matches!(a.start(0), Err(Error::Consumed)));
        let retained = budget.used_bytes();
        b.cancel();
        assert_eq!(budget.used_bytes(), retained); // Private state is gone; Party's lease remains.
        drop((a, b));
        assert_eq!(budget.used_bytes(), 0);
    }
    for after_start in [false, true] {
        let [mut a, mut b] = issue(s, provenance(), context(), &budget).unwrap();
        let frame = if after_start { Some(a.start(0).unwrap()) } else { None };
        let state = a.state.as_mut().unwrap();
        let work = match state { State::Ready(_, w) | State::Opened(_, w, _) => w };
        work.output.clear();
        if after_start {
            let bf = b.start(0).unwrap();
            assert!(matches!(a.finish(bf.as_bytes()), Err(Error::Resource)));
        } else {
            assert!(matches!(a.start(0), Err(Error::Resource)));
        }
        assert!(a.is_consumed());
        drop((a, b, frame));
        assert_eq!(budget.used_bytes(), 0);
    }
    let [mut a, b] = issue(s, provenance(), context(), &budget).unwrap();
    let frame = a.start(0).unwrap();
    drop(b);
    assert!(matches!(a.export_material(), Err(Error::Context)));
    assert_eq!(budget.used_bytes(), r.frame_reservation_bytes);
    drop(frame);
    assert_eq!(budget.used_bytes(), 0);
}
