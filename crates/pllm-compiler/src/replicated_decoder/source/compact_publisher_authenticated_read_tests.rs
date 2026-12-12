use super::*;
use super::super::tests::structural_puma_seam::with_geometry_byte_pair;
use std::cell::Cell;

fn with_pair(run: impl FnOnce(Pair<'_>)) {
    with_geometry_byte_pair(|p, key| {
        let compact = p.compact.as_deref_mut().unwrap();
        let Stage::Collecting(collector) = &mut compact.stage else { panic!("missing collector") };
        let ordinal = collector.payload().unwrap().shapes.iter().position(|(k, _)| k == key).unwrap();
        // Move the actual pair out once. The generated collector retires after
        // this control; its deliberately incomplete census cannot reach EOF.
        let snapshot = collector.phase(compact.manifest_bytes, compact.collection_bytes, 1,
            |state, _, _| Ok(state.snapshots.swap_remove(ordinal))).unwrap();
        let state = collector.payload().unwrap();
        let (original, [controller, _, sponsor]) = collector.seal_census_parts_for_test();
        let directory: &dyn pllm_core::public_file::SnapshotDirectory = collector.directory().as_ref();
        assert!(std::ptr::addr_eq(state.directory.as_ref(), directory));
        collector.directory().check_budget(original.budget()).unwrap();
        let manifest = collector.manifest();
        let tensor = &manifest.tensors[key];
        let Snapshot { raw: RawSnapshot::Bytes(raw), encoded: EncodedSnapshot::Bytes(encoded) } = snapshot
            else { panic!("missing actual byte pair") };
        run(Pair {
            raw,
            encoded,
            root: &state.root,
            authority: Authority {
                original, controller, sponsor, directory,
                scope: Scope {
                    source: manifest.source, composition: manifest.composition, session: manifest.session,
                    role: 1, epoch: 5, ordinal, key, shape: &tensor.shape,
                },
            },
            encoded_digest: tensor.digest,
        });
    });
}

#[test]
fn observed_pair_reuse_checks_exact_q18_and_spends_receipt_once() {
    with_pair(|pair| {
        let authority = pair.authority;
        let root = pair.root.budget();
        let prior = root.used_bytes();
        let before = authority.original.append_ledger_for_test().unwrap();
        let mut proposals = Vec::new();
        let mut receipt = Some(pair.authenticate(authority, || false, |p| proposals.push(p)).unwrap());
        assert_eq!(proposals, [
            IoAttempt::Observe, IoAttempt::Observe,
            IoAttempt::Read { bytes: 17_424, offset: 0 }, IoAttempt::Observe,
            IoAttempt::Read { bytes: 34_848, offset: 0 }, IoAttempt::Observe,
        ]);
        assert_eq!(root.used_bytes(), prior, "issue scratch retired");
        proposals.clear();
        Receipt::consume(&mut receipt, authority, || false, |p| proposals.push(p), |bytes| {
            let expected: Vec<_> = (0..4356).flat_map(|i| {
                let word: i64 = match i { 0 => 0, 1 => -1, 2..=4095 => 1, 4096 => -128, _ => -2 };
                word.to_le_bytes()
            }).collect();
            assert_eq!(bytes, expected);
            assert!(root.used_bytes() >= prior + SLAB_BYTES);
        }).unwrap();
        assert_eq!(proposals, [IoAttempt::Observe, IoAttempt::Read { bytes: 34_848, offset: 0 }, IoAttempt::Observe]);
        assert_eq!(root.used_bytes(), prior, "reuse scratch retired");
        assert_eq!(authority.original.append_ledger_for_test().unwrap(),
            (before.0 + work(17_424, 34_848) + work(0, 34_848), before.1, false));
        assert_eq!(Receipt::consume(&mut receipt, authority, || false, |_| panic!(), |_| panic!()),
            Err(Refusal::Retired));
    });
}

#[test]
fn signed_zero_and_extent_changes_cannot_issue_receipt() {
    for case in 0..3 {
        with_pair(|pair| {
            let expected = match case {
                0 => {
                    assert_eq!(encode_q18_typed(&(-0.0f32).to_le_bytes()).unwrap(), 0);
                    assert_eq!(encode_q18_typed(&0.0f32.to_le_bytes()).unwrap(), 0);
                    pair.raw.overwrite_snapshot_for_tests(0, &0.0f32.to_le_bytes()).unwrap();
                    Refusal::Content
                }
                1 => {
                    pair.raw.truncate_snapshot_for_tests(pair.raw.size() - 1).unwrap();
                    Refusal::Extent
                }
                _ => {
                    pair.encoded.overwrite_snapshot_for_tests(pair.encoded.size(), &[0]).unwrap();
                    Refusal::Extent
                }
            };
            let authority = pair.authority;
            assert_eq!(pair.authenticate(authority, || false, |_| {}).err(), Some(expected));
        });
    }
}

#[test]
fn equal_length_encoded_mutation_after_issue_cannot_supply_loan() {
    with_pair(|pair| {
        let authority = pair.authority;
        let mut receipt = Some(pair.authenticate(authority, || false, |_| {}).unwrap());
        let file = &receipt.as_ref().unwrap().pair.encoded;
        file.overwrite_snapshot_for_tests(0, &1i64.to_le_bytes()).unwrap();
        assert_eq!(Receipt::consume(&mut receipt, authority, || false, |_| {}, |_| panic!()),
            Err(Refusal::Content));
        assert!(receipt.is_none());
    });
}

#[test]
fn short_physical_read_after_extent_observation_never_retries_or_lends() {
    with_pair(|pair| {
        let authority = pair.authority;
        let mut receipt = Some(pair.authenticate(authority, || false, |_| {}).unwrap());
        let file = receipt.as_ref().unwrap().pair.encoded.clone();
        let mut attempts = 0;
        assert_eq!(Receipt::consume(&mut receipt, authority, || false, |proposal| {
            if matches!(proposal, IoAttempt::Read { .. }) {
                attempts += 1;
                file.truncate_snapshot_for_tests(file.size() - 1).unwrap();
            }
        }, |_| panic!()), Err(Refusal::Io));
        assert_eq!(attempts, 1);
        assert!(receipt.is_none());
    });
}

#[test]
fn actual_descriptor_alias_is_rejected_even_with_matching_digest() {
    with_pair(|pair| {
        let alias = pair.raw.clone();
        assert_eq!(pair.raw.digest(), alias.digest());
        assert!(matches!(observe_pair(&pair.raw, &alias, &mut |_| Ok(())), Err(Refusal::Binding)));
    });
}

#[test]
fn mismatched_scope_or_sponsor_burns_receipt_before_io() {
    for case in 0..9 {
        with_pair(|pair| {
            let authority = pair.authority;
            let foreign = OwnedBudget::new(1 << 20).unwrap();
            let foreign_sponsor = foreign.charge_external(1).unwrap();
            let mut other = authority;
            match case {
                0 => other.scope.role += 1,
                1 => other.scope.epoch += 1,
                2 => other.scope.ordinal += 1,
                3 => other.scope.key = "foreign.key",
                4 => other.scope.shape = &[4356],
                5 => other.scope.source[0] ^= 1,
                6 => other.scope.session[0] ^= 1,
                7 => other.sponsor = &foreign_sponsor,
                _ => other.controller = authority.sponsor,
            }
            let mut receipt = Some(pair.authenticate(authority, || false, |_| {}).unwrap());
            assert_eq!(Receipt::consume(&mut receipt, other, || false, |_| panic!(), |_| panic!()),
                Err(Refusal::Binding));
            assert!(receipt.is_none());
        });
    }
}

#[test]
fn cancellation_after_read_authorization_burns_receipt_before_loan() {
    with_pair(|pair| {
        let cancelled = Cell::new(false);
        let authority = pair.authority;
        let mut receipt = Some(pair.authenticate(authority, || false, |_| {}).unwrap());
        assert_eq!(Receipt::consume(&mut receipt, authority, || cancelled.get(), |proposal| {
            if matches!(proposal, IoAttempt::Read { .. }) {
                cancelled.set(true);
            }
        }, |_| panic!()), Err(Refusal::Cancelled));
        assert!(receipt.is_none());
    });
}

#[test]
fn budget_minus_one_refuses_before_any_observation_or_read() {
    for short in [0, 1] {
        with_pair(|pair| {
            let authority = pair.authority;
            let (used, limit, _) = authority.original.append_ledger_for_test().unwrap();
            let debit = work(pair.raw.size() as usize, pair.encoded.size() as usize);
            authority.original.prepay_primitive_work(authority.controller, limit - used - debit + short).unwrap();
            let attempts = Cell::new(0);
            let result = pair.authenticate(authority, || false, |_| attempts.set(attempts.get() + 1));
            if short == 0 {
                assert!(result.is_ok());
                assert_eq!(attempts.get(), 6);
                assert_eq!(authority.original.append_ledger_for_test().unwrap(), (limit, limit, false));
            } else {
                assert!(matches!(result, Err(Refusal::Budget)));
                assert_eq!(attempts.get(), 0);
                assert_eq!(authority.original.append_ledger_for_test().unwrap(), (limit - debit + 1, limit, true));
            }
        });
    }
    with_pair(|pair| {
        let authority = pair.authority;
        let debit = work(0, pair.encoded.size() as usize);
        let mut receipt = Some(pair.authenticate(authority, || false, |_| {}).unwrap());
        let (used, limit, _) = authority.original.append_ledger_for_test().unwrap();
        authority.original.prepay_primitive_work(authority.controller, limit - used - debit + 1).unwrap();
        assert_eq!(Receipt::consume(&mut receipt, authority, || false, |_| panic!(), |_| panic!()),
            Err(Refusal::Budget));
        assert!(receipt.is_none());
        assert_eq!(authority.original.append_ledger_for_test().unwrap(), (limit - debit + 1, limit, true));
    });
}
