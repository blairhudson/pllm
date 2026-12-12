use super::*;
use super::super::tests::structural_puma_seam::{with_geometry_byte_pair, with_tied_geometry_pair};
use std::cell::Cell;

fn with_pair(run: impl FnOnce(Pair<'_>)) {
    with_geometry_byte_pair(|p, key| take_pair(p, key, run));
}

fn take_pair(p: &mut Publisher, key: &str, run: impl FnOnce(Pair<'_>)) {
    let compact = p.compact.as_deref_mut().unwrap();
    let Stage::Collecting(collector) = &mut compact.stage else { panic!("missing collector") };
    let ordinal = collector.payload().unwrap().shapes.iter().position(|(k, _)| k == key).unwrap();
    // Move the finished pair out once; the subsequent pair borrow pins the
    // collector. The remaining snapshots do not enter this tensor's EOF.
    let snapshot = collector.phase(compact.manifest_bytes, compact.collection_bytes, 1, |state, _, _| {
        check_collection_closed(state).map_err(|_| Error::Binding)?;
        Ok(state.snapshots.swap_remove(ordinal))
    }).unwrap();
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
            original, controller, sponsor, directory: &state.directory,
            scope: Scope {
                source: manifest.source, composition: manifest.composition, session: manifest.session,
                role: 1, epoch: 5, ordinal, key, shape: &tensor.shape,
            },
        },
        encoded_digest: tensor.digest,
        tied_embedding: plan_ties_lookup_and_readout(original, key),
    });
}

// Retain the original one-slab lender unit tests at the primitive boundary.
// This adapter does not mint the closed owner required by tied_use.
impl Receipt<'_> {
    fn consume(
        slot: &mut Option<Self>,
        authority: Authority<'_>,
        cancelled: impl Fn() -> bool,
        attempt: impl FnMut(IoAttempt),
        use_bytes: impl FnOnce(&[u8]),
    ) -> Result<(), Refusal> {
        let receipt = slot.take().ok_or(Refusal::Retired)?;
        assert_eq!(receipt.census.count, 1);
        let mut use_bytes = Some(use_bytes);
        receipt.lend_pass(authority, cancelled, attempt, |_, bytes| {
            use_bytes.take().unwrap()(bytes);
            Ok(())
        })
    }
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
        assert_eq!(root.used_bytes(), prior + census_charge(), "only census stays charged");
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

fn census_charge() -> usize {
    size_of::<Census>() + size_of::<OwnedExternalCharge>()
}

const TIED_BYTES: usize = 131 * 130 * 8;
const TAIL_BYTES: usize = TIED_BYTES - SLAB_BYTES;
const HEAD_READ: IoAttempt = IoAttempt::Read { bytes: SLAB_BYTES, offset: 0 };
const TAIL_READ: IoAttempt = IoAttempt::Read { bytes: TAIL_BYTES, offset: SLAB_BYTES as u64 };

fn with_tied_pair(run: impl FnOnce(Pair<'_>)) {
    with_tied_geometry_pair(|p, key| take_pair(p, key, |pair| {
        assert_eq!(pair.authority.original.plan().model_family, "qwen3");
        assert!(pair.tied_embedding, "prefill and decode must both tie lookup and readout");
        assert_eq!(pair.authority.scope.shape, &[131, 130]);
        assert_eq!(pair.raw.size(), (TIED_BYTES / 2) as u64);
        assert_eq!(pair.encoded.size(), TIED_BYTES as u64);
        run(pair);
    }));
}

#[test]
fn observed_eof_covers_two_slabs_then_both_tied_edges_reread_the_same_owner() {
    with_tied_pair(|pair| {
        let authority = pair.authority;
        let root = pair.root.budget();
        let prior_bytes = root.used_bytes();
        assert_eq!((TIED_BYTES, TAIL_BYTES), (136_240, 5_168));
        let issue_work = work(TIED_BYTES / 2, TIED_BYTES);
        let eof_work = encoded_pass_work(TIED_BYTES, true);
        let use_work = work(0, TIED_BYTES);
        let total_work = issue_work + eof_work + 2 * use_work;
        assert_eq!((issue_work, eof_work, use_work, total_work),
            (1_217_560, 712_016, 579_840, 3_089_256));
        let ledger = || authority.original.append_ledger_for_test().unwrap();
        let (used, limit, burned) = ledger();
        assert!(!burned);
        let remaining = limit.checked_sub(used).expect("tied fixture ledger within limit");
        assert!(remaining >= total_work,
            "tied fixture ledger has {remaining} work left before issue; need {total_work}");
        let mut proposals = Vec::new();
        let receipt = pair.authenticate(authority, || false, |op| proposals.push(op)).unwrap();
        assert_eq!(proposals, [
            IoAttempt::Observe, IoAttempt::Observe,
            IoAttempt::Read { bytes: SLAB_BYTES / 2, offset: 0 }, IoAttempt::Observe,
            HEAD_READ, IoAttempt::Observe,
            IoAttempt::Read { bytes: TAIL_BYTES / 2, offset: (SLAB_BYTES / 2) as u64 }, IoAttempt::Observe,
            TAIL_READ, IoAttempt::Observe,
        ]);
        assert_eq!(ledger(), (used + issue_work, limit, false));
        let identity = receipt.encoded_identity;
        proposals.clear();
        let mut closed = Some(receipt.close_observed(authority, || false, |op| proposals.push(op)).unwrap());
        assert_eq!(proposals, [IoAttempt::Observe, HEAD_READ, TAIL_READ, IoAttempt::Observe]);
        assert!(closed.as_ref().unwrap().receipt.encoded_identity == identity);
        assert_eq!(root.used_bytes(), prior_bytes + census_charge());
        let mut expected_used = used + issue_work + eof_work;
        assert_eq!(ledger(), (expected_used, limit, false));
        for (edge, retained_bytes) in [(Edge::Lookup, census_charge()), (Edge::Readout, 0)] {
            proposals.clear();
            let mut observed = 0;
            ObservedEof::tied_use(&mut closed, edge, authority, || false, |op| proposals.push(op),
                |offset, bytes| {
                    assert_eq!(offset, observed);
                    assert_eq!(bytes.len(), (TIED_BYTES - offset).min(SLAB_BYTES));
                    for (i, raw) in bytes.chunks_exact(8).enumerate() {
                        let expected = if offset == 0 && i == 0 { 0 } else { 1 << 16 };
                        assert_eq!(i64::from_le_bytes(raw.try_into().unwrap()), expected);
                    }
                    observed += bytes.len();
                    Ok(())
                }).unwrap();
            assert_eq!(observed, TIED_BYTES);
            assert_eq!(proposals, [
                IoAttempt::Observe, HEAD_READ, IoAttempt::Observe,
                IoAttempt::Observe, TAIL_READ, IoAttempt::Observe,
            ]);
            expected_used += use_work;
            assert_eq!(ledger(), (expected_used, limit, false));
            assert_eq!(root.used_bytes(), prior_bytes + retained_bytes);
        }
        assert!(closed.is_none());
        assert_eq!(ObservedEof::tied_use(&mut closed, Edge::Readout, authority, || false,
            |_| panic!(), |_, _| panic!()), Err(Refusal::Retired));
    });
}

#[test]
fn generated_handoff_refuses_a_live_writer_even_after_the_last_tensor() {
    with_tied_geometry_pair(|p, _| {
        let compact = p.compact.as_deref_mut().unwrap();
        let Stage::Collecting(collector) = &mut compact.stage else { panic!("missing collector") };
        collector.phase(compact.manifest_bytes, compact.collection_bytes, 1, |state, _, _| {
            check_collection_closed(state).unwrap();
            let pending = GeometryActive::new(1, 1, &state.directory, true).unwrap();
            state.geometry_active = Some(pending);
            assert_eq!(check_collection_closed(state), Err(Refusal::Census));
            drop(state.geometry_active.take());
            Ok(())
        }).unwrap();
    });
}

#[test]
fn untied_pair_cannot_mint_the_tied_owner() {
    with_pair(|pair| {
        let authority = pair.authority;
        let receipt = pair.authenticate(authority, || false, |_| {}).unwrap();
        assert_eq!(receipt.close_observed(authority, || false, |_| panic!()).err(),
            Some(Refusal::Binding));
    });
}

#[test]
fn observed_eof_refuses_missing_duplicate_reordered_or_padded_tail_without_io() {
    for case in 0..4 {
        with_tied_pair(|pair| {
            let authority = pair.authority;
            let root = pair.root.budget();
            let prior_bytes = root.used_bytes();
            let mut receipt = pair.authenticate(authority, || false, |_| {}).unwrap();
            match case {
                0 => receipt.census.count = 1,
                1 => receipt.census.entries[1] = receipt.census.entries[0],
                2 => receipt.census.entries.swap(0, 1),
                _ => receipt.census.entries[1].bytes = SLAB_BYTES,
            }
            assert_eq!(receipt.close_observed(authority, || false, |_| panic!()).err(), Some(Refusal::Census));
            assert_eq!(root.used_bytes(), prior_bytes);
        });
    }
}

#[test]
fn observed_eof_refuses_equal_digest_replacement_and_late_tail_mutation() {
    for replace in [false, true] {
        with_tied_pair(|pair| {
            let authority = pair.authority;
            let mut receipt = pair.authenticate(authority, || false, |_| {}).unwrap();
            let alias = receipt.pair.encoded.clone();
            if replace {
                // Adversarial fixture, outside the candidate's quoted work.
                let bytes: Vec<_> = (0..TIED_BYTES / 8)
                    .flat_map(|i| (if i == 0 { 0i64 } else { 1i64 << 16 }).to_le_bytes())
                    .collect();
                let mut writer = PublicByteFileWriter::new_computed_in_typed(
                    alias.size(), Arc::clone(authority.directory),
                ).unwrap();
                for chunk in bytes.chunks(SLAB_BYTES) {
                    writer.write_typed(chunk).unwrap();
                }
                let replacement = writer.finish_typed().unwrap();
                assert_eq!(replacement.digest(), alias.digest());
                receipt.pair.encoded = replacement;
                assert_eq!(receipt.close_observed(authority, || false, |_| {}).err(), Some(Refusal::Binding));
            } else {
                let mut proposals = Vec::new();
                let refused = receipt.close_observed(authority, || false, |op| {
                    proposals.push(op);
                    if op == TAIL_READ {
                        alias.overwrite_snapshot_for_tests(SLAB_BYTES as u64, &0i64.to_le_bytes()).unwrap();
                    }
                });
                assert_eq!(refused.err(), Some(Refusal::Content));
                assert_eq!(proposals, [IoAttempt::Observe, HEAD_READ, TAIL_READ]);
            }
        });
    }
}

#[test]
fn observed_eof_independently_checks_whole_digest_after_matching_the_slab_table() {
    with_tied_pair(|pair| {
        let authority = pair.authority;
        let mut receipt = pair.authenticate(authority, || false, |_| {}).unwrap();
        let changed_tail = 0i64.to_le_bytes().repeat(TAIL_BYTES / 8);
        for offset in (SLAB_BYTES..TIED_BYTES).step_by(8) {
            receipt.pair.encoded.overwrite_snapshot_for_tests(offset as u64, &[0; 8]).unwrap();
        }
        receipt.census.entries[1].digest = digest(&changed_tail);
        let mut proposals = Vec::new();
        assert_eq!(receipt.close_observed(authority, || false, |op| proposals.push(op)).err(),
            Some(Refusal::Content));
        assert_eq!(proposals, [IoAttempt::Observe, HEAD_READ, TAIL_READ, IoAttempt::Observe]);
    });
}

#[test]
fn observed_eof_has_one_tail_attempt_and_requires_exact_physical_extent() {
    for trailing in [false, true] {
        with_tied_pair(|pair| {
            let authority = pair.authority;
            let receipt = pair.authenticate(authority, || false, |_| {}).unwrap();
            let alias = receipt.pair.encoded.clone();
            let mut proposals = Vec::new();
            let result = receipt.close_observed(authority, || false, |op| {
                if op == TAIL_READ {
                    if trailing {
                        alias.overwrite_snapshot_for_tests(alias.size(), &[0]).unwrap();
                    } else {
                        alias.truncate_snapshot_for_tests(alias.size() - 1).unwrap();
                    }
                }
                proposals.push(op);
            });
            if trailing {
                assert_eq!(result.err(), Some(Refusal::Extent));
                assert_eq!(proposals, [IoAttempt::Observe, HEAD_READ, TAIL_READ, IoAttempt::Observe]);
            } else {
                assert_eq!(result.err(), Some(Refusal::Io));
                assert_eq!(proposals, [IoAttempt::Observe, HEAD_READ, TAIL_READ]);
            }
        });
    }
}

#[test]
fn observed_eof_cannot_certify_an_earlier_window_after_a_later_read() {
    with_tied_pair(|pair| {
        let authority = pair.authority;
        let receipt = pair.authenticate(authority, || false, |_| {}).unwrap();
        let alias = receipt.pair.encoded.clone();
        let mut closed = Some(receipt.close_observed(authority, || false, |op| {
            if op == TAIL_READ {
                alias.overwrite_snapshot_for_tests(0, &1i64.to_le_bytes()).unwrap();
            }
        }).unwrap());
        assert_eq!(ObservedEof::tied_use(&mut closed, Edge::Lookup, authority, || false, |_| {},
            |_, _| panic!("changed earlier slab cannot be lent")), Err(Refusal::Content));
        assert!(closed.is_none());
    });
}

#[test]
fn tied_readout_is_separate_eligibility_and_detects_mutation_after_lookup() {
    for case in 0..4 {
        with_tied_pair(|pair| {
            let authority = pair.authority;
            let alias = pair.encoded.clone();
            let receipt = pair.authenticate(authority, || false, |_| {}).unwrap();
            let mut closed = Some(receipt.close_observed(authority, || false, |_| {}).unwrap());
            if case == 0 {
                assert_eq!(ObservedEof::tied_use(&mut closed, Edge::Readout, authority, || false,
                    |_| panic!(), |_, _| panic!()), Err(Refusal::Binding));
            } else {
                ObservedEof::tied_use(&mut closed, Edge::Lookup, authority, || false, |_| {},
                    |_, _| Ok(())).unwrap();
                let mut other = authority;
                if case == 1 {
                    other.scope.epoch += 1;
                }
                if case == 3 {
                    alias.overwrite_snapshot_for_tests(0, &1i64.to_le_bytes()).unwrap();
                }
                let edge = if case == 2 { Edge::Lookup } else { Edge::Readout };
                assert_eq!(ObservedEof::tied_use(&mut closed, edge, other, || false,
                    |_| assert_eq!(case, 3), |_, _| panic!()),
                    Err(if case == 3 { Refusal::Content } else { Refusal::Binding }));
            }
            assert!(closed.is_none());
        });
    }
}

#[test]
fn observed_eof_cancellation_after_authorization_callback_preempts_a_short_read() {
    with_tied_pair(|pair| {
        let authority = pair.authority;
        let alias = pair.encoded.clone();
        let cancelled = Cell::new(false);
        let receipt = pair.authenticate(authority, || false, |_| {}).unwrap();
        let result = receipt.close_observed(authority, || cancelled.get(), |op| {
            if op == TAIL_READ {
                alias.truncate_snapshot_for_tests(SLAB_BYTES as u64).unwrap();
                cancelled.set(true);
            }
        });
        // A physical attempt here would instead return UnexpectedEof/Io.
        assert_eq!(result.err(), Some(Refusal::Cancelled));
    });
}

#[test]
fn observed_eof_budget_minus_one_refuses_before_io_without_refunding_issue() {
    for short in [0, 1] {
        with_tied_pair(|pair| {
            let authority = pair.authority;
            let receipt = pair.authenticate(authority, || false, |_| {}).unwrap();
            let debit = encoded_pass_work(TIED_BYTES, true);
            let (used, limit, _) = authority.original.append_ledger_for_test().unwrap();
            authority.original.prepay_primitive_work(authority.controller, limit - used - debit + short).unwrap();
            let attempts = Cell::new(0);
            let result = receipt.close_observed(authority, || false, |_| attempts.set(attempts.get() + 1));
            if short == 0 {
                assert!(result.is_ok());
                assert_eq!(attempts.get(), 4);
                assert_eq!(authority.original.append_ledger_for_test().unwrap(), (limit, limit, false));
            } else {
                assert_eq!(result.err(), Some(Refusal::Budget));
                assert_eq!(attempts.get(), 0);
                assert_eq!(authority.original.append_ledger_for_test().unwrap(), (limit - debit + 1, limit, true));
            }
        });
    }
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
