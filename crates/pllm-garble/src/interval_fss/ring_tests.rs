use super::*;

// Deterministic entropy is a test fixture, never an online randomness source.
fn scripted_random(gamma: u64, split: u64) -> impl FnMut(&mut [u8]) -> Result<(), Error> {
    let mut call = 0u8;
    move |bytes| {
        if call == 0 {
            assert_eq!(bytes.len(), 16);
            bytes[..8].copy_from_slice(&gamma.to_le_bytes());
            bytes[8..].copy_from_slice(&split.to_le_bytes());
        } else {
            bytes.fill(call.wrapping_mul(71));
        }
        call += 1;
        Ok(())
    }
}

fn cyclic_keys(bits: u8, output_bits: u8, r: u64) -> [RingComparison; 2] {
    let mask = (1u64 << bits) - 1;
    let (keys, shares) = RingComparison::issue_uniform_split(
        bits,
        output_bits,
        usize::MAX,
        scripted_random(r.wrapping_sub(1) & mask, mask),
    )
    .unwrap();
    assert_eq!(shares[0].wrapping_add(shares[1]) & mask, r);
    keys
}

fn assert_cyclic(
    keys: &[RingComparison; 2],
    bits: u8,
    output_bits: u8,
    r: u64,
    x: u64,
    start: u64,
    length: u64,
) {
    let mask = (1u64 << bits) - 1;
    let opened = x.wrapping_add(r) & mask;
    let a = keys[0].eval_public_cyclic_interval(0, opened, start, length).unwrap();
    let b = keys[1].eval_public_cyclic_interval(1, opened, start, length).unwrap();
    assert_eq!(
        a.wrapping_add(b) & ((1u64 << output_bits) - 1),
        u64::from((x.wrapping_sub(start) & mask) < length),
        "bits={bits} output={output_bits} r={r} x={x} start={start} length={length}"
    );
}

// Key reuse below checks algebra only, not permission to reuse online material.
#[test]
fn public_cyclic_interval_thresholds_exhaustive() {
    for bits in 1..=6 {
        let n = 1u64 << bits;
        for output_bits in [1, 5, 50] {
            for r in 0..n {
                let keys = cyclic_keys(bits, output_bits, r);
                for x in 0..n {
                    for length in 0..=n {
                        assert_cyclic(&keys, bits, output_bits, r, x, 0, length);
                    }
                }
            }
        }
    }
}

#[test]
fn public_cyclic_interval_all_small_cycles() {
    for bits in 1..=4 {
        let n = 1u64 << bits;
        for output_bits in [1, 5, 50] {
            for r in 0..n {
                let keys = cyclic_keys(bits, output_bits, r);
                for x in 0..n {
                    for start in 0..n {
                        for length in 0..=n {
                            assert_cyclic(&keys, bits, output_bits, r, x, start, length);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn public_cyclic_interval_large_boundaries() {
    for bits in 5..=50 {
        let n = 1u64 << bits;
        let points = [0, 1, n / 2 - 1, n / 2, n - 2, n - 1];
        let lengths = [0, 1, n / 2 - 1, n / 2, n - 2, n - 1, n];
        for output_bits in [1, 5, 50] {
            for r in points {
                let keys = cyclic_keys(bits, output_bits, r);
                for x in points {
                    for start in points {
                        for length in lengths {
                            assert_cyclic(&keys, bits, output_bits, r, x, start, length);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn public_cyclic_interval_signed_mapping() {
    for bits in [1, 2, 5, 32, 50] {
        let n = 1u64 << bits;
        let half = (n / 2) as i64;
        let points = [-half, -half + 1, -1, 0, half - 1];
        for output_bits in [1, 5, 50] {
            for r in [0, 1, n / 2, n - 1] {
                let keys = cyclic_keys(bits, output_bits, r);
                for x in points {
                    // Two's-complement signed order rebased to [0, N).
                    let rebased = ((x as u64) & (n - 1)) ^ (n / 2);
                    assert_eq!(rebased, (x + half) as u64);
                    for low in points {
                        for high in points {
                            if low > high {
                                continue;
                            }
                            let start = (low + half) as u64;
                            let length = (high - low + 1) as u64;
                            let opened = (rebased + r) & (n - 1);
                            let a = keys[0].eval_public_cyclic_interval(0, opened, start, length).unwrap();
                            let b = keys[1].eval_public_cyclic_interval(1, opened, start, length).unwrap();
                            assert_eq!(a.wrapping_add(b) & ((1u64 << output_bits) - 1),
                                u64::from(low <= x && x <= high));
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn uniform_split_mask_offset_and_outputs() {
    // Bijective gamma -> r mapping is algebraic, not a statistical RNG claim.
    for bits in 1..=6 {
        let n = 1u64 << bits;
        for output_bits in [1, 5, 50] {
            for gamma in 0..n {
                for split in [0, n - 1] {
                    // High setup bits must be masked, including gamma=N-1 -> r=0.
                    let (keys, shares) = RingComparison::issue_uniform_split(
                        bits, output_bits, usize::MAX,
                        scripted_random(gamma | !(n - 1), split | !(n - 1)),
                    ).unwrap();
                    assert_eq!(shares[0], (split + 1) & (n - 1));
                    assert_eq!(shares[1], gamma.wrapping_sub(split) & (n - 1));
                    let r = (gamma + 1) & (n - 1);
                    assert_eq!(shares[0].wrapping_add(shares[1]) & (n - 1), r);
                    for x in 0..n {
                        for length in [0, 1, n / 2, n - 1, n] {
                            assert_cyclic(&keys, bits, output_bits, r, x, n - 1, length);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn uniform_split_refuses_before_entropy() {
    use crate::shared_affine_lookup_reference::joint_basis_test_hooks as hooks;
    use crate::shared_allocation::{OwnedBudget, MAX_ALLOCATION_BYTES};

    for (bits, output_bits) in [(0, 5), (51, 5), (5, 0), (5, 51)] {
        let mut calls = 0;
        let result = RingComparison::issue_uniform_split(bits, output_bits, usize::MAX, |_| {
            calls += 1;
            Err(Error::Randomness)
        });
        assert!(matches!(result, Err(Error::Domain)));
        assert_eq!(calls, 0);
    }
    let cost = RingComparison::resources(5, 50).unwrap();
    let mut calls = 0;
    let result = RingComparison::issue_uniform_split(5, 50, cost.combined_allocation_bytes - 1, |_| {
        calls += 1;
        Err(Error::Randomness)
    });
    assert!(matches!(result, Err(Error::Resource)));
    assert_eq!(calls, 0);

    let owned = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let (identity, used) = owned.budget().test_snapshot();
    let config = |fault| hooks::Config {
        counter: owned.test_counter_weak(), expected_identity: identity,
        expected_charge: used,
        expected_updates: owned.budget().test_accounting_updates(), fault,
    };
    for ordinal in 0..2 {
        let guard = hooks::install(config(Some(hooks::Fault {
            kind: hooks::Kind::DcfReserve, ordinal, prefix: 0, unwind: false,
        })));
        let mut setup_calls = 0;
        let result = RingComparison::issue_uniform_split(5, 50, usize::MAX, |_| {
            setup_calls += 1;
            Err(Error::Randomness)
        });
        assert!(matches!(result, Err(Error::Resource)));
        assert_eq!(setup_calls, 0);
        let snapshot = guard.snapshot();
        hooks::assert_valid(&snapshot);
        let count = |kind| snapshot.records[..snapshot.len].iter().flatten()
            .filter(|record| record.event.kind == kind).count();
        assert_eq!(count(hooks::Kind::DcfReserve), ordinal + 1);
        assert_eq!(count(hooks::Kind::DcfCapacity), ordinal);
        assert_eq!(count(hooks::Kind::DcfEntropy), 0);
        // Second-reserve failure retires an empty first Vec: no Correction
        // destructor exists yet. Capacity observation is not a Vec-drop proof.
        assert_eq!(count(hooks::Kind::KeyDrop), 0);
        assert_eq!(count(hooks::Kind::CorrectionDrop), 0);
    }
    // Setup is the first callback, distinct from the two root entropy hooks.
    for root_fault in [None, Some(0), Some(1)] {
        let fault = root_fault.map(|ordinal| hooks::Fault {
            kind: hooks::Kind::DcfEntropy, ordinal, prefix: 7, unwind: false,
        });
        let guard = hooks::install(config(fault));
        let mut setup_calls = 0;
        let result = RingComparison::issue_uniform_split(5, 50, usize::MAX, |bytes| {
            setup_calls += 1;
            let snapshot = guard.snapshot();
            hooks::assert_valid(&snapshot);
            assert_eq!(snapshot.len, 4); // Both real reserves/capacities first.
            assert_eq!(bytes.len(), 16);
            bytes.fill(0xa5);
            if root_fault.is_none() { Err(Error::Randomness) } else { Ok(()) }
        });
        assert!(matches!(result, Err(Error::Randomness)));
        assert_eq!(setup_calls, 1);
        let snapshot = guard.snapshot();
        hooks::assert_valid(&snapshot);
        assert_eq!(snapshot.len, 4 + root_fault.map_or(0, |ordinal| ordinal + 1));
        assert!(snapshot.records[..snapshot.len].iter().flatten().all(|record|
            record.event.kind != hooks::Kind::KeyDrop
                && record.event.kind != hooks::Kind::CorrectionDrop));
    }
    // Successful owners exercise the existing destructor-entry hooks, without
    // claiming completed erasure or physical deallocation of partial owners.
    let guard = hooks::install(config(None));
    let (keys, _) = RingComparison::issue_uniform_split(
        5, 50, usize::MAX, scripted_random(31, 0),
    ).unwrap();
    let before_drop = guard.snapshot();
    hooks::assert_valid(&before_drop);
    let capacities: Vec<_> = before_drop.records[..before_drop.len].iter().flatten()
        .filter(|record| record.event.kind == hooks::Kind::DcfCapacity)
        .map(|record| record.event.amount).collect();
    assert_eq!(capacities.len(), 2);
    for party in 0..2 {
        assert_eq!(capacities[party], keys[party].allocation().key_capacity_bytes);
    }
    let allocation = keys[0].allocation();
    assert_eq!(allocation.combined_allocation_bytes,
        2 * allocation.key_owner_bytes + capacities.iter().sum::<usize>()
            + allocation.issuance_scratch_bytes);
    drop(keys);
    let snapshot = guard.snapshot();
    hooks::assert_valid(&snapshot);
    for (kind, expected) in [(hooks::Kind::KeyDrop, 2), (hooks::Kind::CorrectionDrop, 10)] {
        assert_eq!(snapshot.records[..snapshot.len].iter().flatten()
            .filter(|record| record.event.kind == kind).count(), expected);
    }
}

#[test]
fn public_cyclic_interval_invalid_arguments() {
    for bits in [1, 5, 50] {
        let n = 1u64 << bits;
        for output_bits in [1, 5, 50] {
            let keys = cyclic_keys(bits, output_bits, 0);
            for key in &keys {
                for (party, opened, start, length) in [
                    (2, 0, 0, 0), (0, n, 0, 0), (1, 0, n, 0), (0, 0, 0, n + 1),
                ] {
                    assert_eq!(key.eval_public_cyclic_interval(party, opened, start, length),
                        Err(Error::Domain));
                }
            }
        }
    }
}

#[test]
fn uniform_split_codec_and_allocation_compatibility() {
    use crate::fusefss_backend::{Budget, MAX_ALLOCATION_BYTES};
    let budget = Budget::new(MAX_ALLOCATION_BYTES).unwrap();
    for bits in [1, 5, 32, 50] {
        let n = 1u64 << bits;
        for output_bits in [1, 5, 50] {
            let cost = RingComparison::resources(bits, output_bits).unwrap();
            let raw_cost = compact_dcf::RingComparison::resources(bits, output_bits).unwrap();
            let delta = std::mem::size_of::<RingComparison>()
                - std::mem::size_of::<compact_dcf::RingComparison>();
            assert_eq!(cost.key_owner_bytes, raw_cost.key_owner_bytes + delta);
            assert_eq!(cost.issuance_scratch_bytes, raw_cost.issuance_scratch_bytes + 2 * delta);
            assert_eq!(cost.combined_allocation_bytes, raw_cost.combined_allocation_bytes + 4 * delta);
            let limit = usize::MAX; // Allocator capacity need not equal requested capacity.
            let (keys, shares) = RingComparison::issue_uniform_split(
                bits, output_bits, limit, scripted_random(n - 1, n - 1),
            ).unwrap();
            let (raw, raw_shares) = compact_dcf::RingComparison::issue_uniform_split(
                bits, output_bits, limit - 4 * delta, scripted_random(n - 1, n - 1),
            ).unwrap();
            assert_eq!(shares[0], (raw_shares[0] + 1) & (n - 1));
            assert_eq!(shares[1], raw_shares[1]);
            for party in 0..2 {
                let allocation = keys[party].allocation();
                assert!(allocation.combined_allocation_bytes <= limit);
                assert!(allocation.combined_allocation_bytes >= cost.combined_allocation_bytes);
                assert_eq!(allocation.key_owner_bytes, cost.key_owner_bytes);
                let raw_allocation = raw[party].allocation();
                assert_eq!(allocation.key_capacity_bytes, raw_allocation.key_capacity_bytes);
                assert_eq!(allocation.combined_allocation_bytes,
                    raw_allocation.combined_allocation_bytes + 4 * delta);
                let mut encoded = zeroize::Zeroizing::new(Vec::new());
                let mut raw_encoded = zeroize::Zeroizing::new(Vec::new());
                keys[party].write_material(&mut encoded);
                raw[party].write_material(&mut raw_encoded);
                assert_eq!(encoded.len(), cost.encoded_key_bytes);
                assert_eq!(*encoded, *raw_encoded); // No codec or entropy-sequence change.
                let imported = RingComparison::read_material(&encoded, bits, output_bits, &budget).unwrap();
                for opened in [0, 1, n / 2, n - 1] {
                    for start in [0, n - 1] {
                        for length in [0, 1, n - 1, n] {
                            assert_eq!(
                                imported.eval_public_cyclic_interval(party as u8, opened, start, length),
                                keys[party].eval_public_cyclic_interval(party as u8, opened, start, length)
                            );
                        }
                    }
                    for boundary in [0, 1, n - 1, n] {
                        assert_eq!(imported.eval(party as u8, opened, boundary),
                            keys[party].eval(party as u8, opened, boundary));
                    }
                }
            }
        }
    }
}

fn check(bits: u8, output_bits: u8, r: u64, inputs: &[u64], boundaries: &[u64]) {
    let n = 1u64 << bits;
    let mask = (1u64 << output_bits) - 1;
    let cost = RingComparison::resources(bits, output_bits).unwrap();
    let [a, b] =
        RingComparison::issue(bits, output_bits, r, cost.combined_allocation_bytes).unwrap();
    assert_eq!(a.allocation(), cost);
    assert_eq!(b.allocation(), cost);
    for &p in boundaries {
        let c = RingComparison::lt_correction(bits, output_bits, r, p).unwrap();
        for &x in inputs {
            let opened = (x + r) & (n - 1);
            assert_eq!(
                a.eval_lt_difference(0, opened, p)
                    .unwrap()
                    .wrapping_add(b.eval_lt_difference(1, opened, p).unwrap())
                    .wrapping_add(c)
                    & mask,
                u64::from(x < p),
                "bits={bits} group={output_bits} r={r} p={p} x={x}"
            );
        }
    }
}

#[test]
fn all_small_masks_inputs_original_boundaries_and_sentinels() {
    for bits in 1..=4 {
        let n = 1u64 << bits;
        let inputs: Vec<_> = (0..n).collect();
        let boundaries: Vec<_> = (0..=n).collect();
        for output_bits in [1, 5, 50] {
            for r in 0..n {
                check(bits, output_bits, r, &inputs, &boundaries);
            }
        }
    }
}

#[test]
fn ring50_zero_mask_wraps_and_source_width_endpoints() {
    let n = 1u64 << 50;
    let points = [
        0,
        1,
        63,
        64,
        (1 << 32) - 1,
        1 << 32,
        (1 << 37) - 1,
        n / 2 - 1,
        n / 2,
        n - 2,
        n - 1,
    ];
    let mut boundaries = points.to_vec();
    boundaries.push(n);
    for r in points {
        check(50, 50, r, &points, &boundaries);
    }
}

#[test]
fn ring32_legacy_universal_outputs_and_invalid_words() {
    let n = 1u64 << 32;
    let points = [0, 1, n / 2, n - 1];
    for r in points {
        let [a, b] = Comparison::issue(32, r as u32).unwrap();
        let [c, d] = RingComparison::issue(32, 32, r, usize::MAX).unwrap();
        for u in points {
            for p in points {
                assert_eq!(
                    a.eval(0, u as u32, p as u32)
                        .wrapping_add(b.eval(1, u as u32, p as u32)),
                    c.eval(0, u, p)
                        .unwrap()
                        .wrapping_add(d.eval(1, u, p).unwrap()) as u32
                );
            }
        }
    }
    assert!(matches!(
        RingComparison::issue(50, 50, 1 << 50, usize::MAX),
        Err(Error::Domain)
    ));
    assert!(matches!(
        RingComparison::issue(50, 50, 0, 0),
        Err(Error::Resource)
    ));
    for (bits, output_bits, r, p) in [
        (0, 50, 0, 0),
        (51, 50, 0, 0),
        (50, 0, 0, 0),
        (50, 51, 0, 0),
        (3, 3, 8, 0),
        (3, 3, 0, 9),
    ] {
        assert_eq!(
            RingComparison::lt_correction(bits, output_bits, r, p),
            Err(Error::Domain)
        );
    }
    let [a, _] = RingComparison::issue(3, 3, 0, usize::MAX).unwrap();
    assert_eq!(a.eval(2, 0, 0), Err(Error::Domain));
    assert_eq!(a.eval(0, 8, 0), Err(Error::Domain));
    assert_eq!(a.eval(0, 0, 9), Err(Error::Domain));
}
