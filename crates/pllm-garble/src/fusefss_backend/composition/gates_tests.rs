use super::super::super::MAX_ALLOCATION_BYTES;
use super::*;

fn range(min: i64, max: i64) -> InputRange {
    InputRange { min, max }
}
fn full_budget() -> Budget {
    Budget::new(MAX_ALLOCATION_BYTES).unwrap()
}

#[test]
fn gated_silu_rescale_modes_preserve_signed_floor_without_releasing_intermediates() {
    use super::super::cache::{Limits, SourceTableCache};
    let budget = full_budget();
    let cache = SourceTableCache::new(
        [82; 32],
        Limits {
            max_entries: 1,
            max_retained_bytes: super::super::MAX_PLAN_BYTES,
        },
        &budget,
    )
    .unwrap();
    let bound = range(-8192, 8192);
    for split in [false, true] {
        let (plan, layout) = gated_silu_cached(bound, bound, split, &cache).unwrap();
        assert_eq!(layout.final_outputs, 0..1);
        assert!(layout.intermediates.is_empty());
        let plan = plan.repeat_tensor(2).unwrap();
        let mask = (1 << 50) - 1;
        assert_eq!(
            protected(&plan, &[-4096, 4095, 4096, -4095]),
            [(1u64 << 50) - 1101, (1u64 << 50) - 2995].map(|word| word & mask)
        );
    }
    assert!(matches!(
        gated_silu_cached(bound, range(-(1 << 48), 1 << 48), false, &cache),
        Err(Error::Domain)
    ));
}

#[test]
fn complete_public_copy_cost_counts_every_lookup_and_active_row() {
    let budget = full_budget();
    // Independently counted 256-entry chunks, including complete zero-support
    // intervals: boundary u64s plus two u64 coefficients per interval, two roles.
    for (k, bytes) in [(768, 3_174_352), (1024, 6_348_752)] {
        let (plan, _) = reciprocal(k, range(64, 64 * k as i64), &budget).unwrap();
        assert_eq!(plan.resources().public_table_copy_bytes_total, bytes);
        assert!(bytes > plan.resources().public_table_reservation_bytes);
        drop(plan);
        assert_eq!(budget.used_bytes(), 0);
    }
    let (plan, _) = softmax(
        &[range(-131072, 131072); 4],
        &[true, false, true, true],
        &budget,
    )
    .unwrap();
    // Three active rows each copy E0 and E1, followed by one k3 reciprocal.
    assert_eq!(plan.resources().public_table_copy_bytes_total, 86_464);
    drop(plan);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn public_numeric_proofs_reject_before_tables() {
    let budget = full_budget();
    for bad in [range(1, 0), range(-(1 << 37) - 1, 0), range(0, 1 << 37)] {
        assert!(matches!(silu(bad, &budget), Err(Error::Domain)));
        assert_eq!(budget.used_bytes(), 0);
    }
    for bad in [range(-1, 1), range(0, 65536), range(3, 2)] {
        assert!(matches!(nexp(bad, &budget), Err(Error::Domain)));
        assert_eq!(budget.used_bytes(), 0);
    }
    for (k, bad) in [
        (0, range(64, 64)),
        (1025, range(64, 64)),
        (1, range(63, 64)),
        (2, range(64, 129)),
    ] {
        assert!(matches!(reciprocal(k, bad, &budget), Err(Error::Domain)));
        assert_eq!(budget.used_bytes(), 0);
    }
}

#[test]
fn public_shape_mask_and_subtraction_obligations() {
    assert_eq!(check_softmax(&[], &[]), Err(Error::Domain));
    assert_eq!(check_softmax(&[range(0, 0)], &[]), Err(Error::Domain));
    assert_eq!(check_softmax(&[range(0, 0)], &[false]), Err(Error::Domain));
    assert_eq!(
        check_softmax(&[range(0, 0); 1025], &[true; 1025]),
        Err(Error::Domain)
    );
    assert_eq!(
        check_softmax(&[range(-(1 << 49), 0)], &[true]),
        Err(Error::Domain)
    );
    assert_eq!(check_softmax(&[range(-(1 << 49), -1)], &[true]), Ok(1));
    assert_eq!(
        check_softmax(
            &[range(-(1 << 49), -1), range((1 << 49) - 1, (1 << 49) - 1)],
            &[true, false]
        ),
        Ok(1)
    );
    assert_eq!(check_softmax(&[range(0, (1 << 49) - 1)], &[true]), Ok(1));
    assert_eq!(
        check_softmax(&[range(0, 0), range(1 << 49, 1 << 49)], &[true, false]),
        Err(Error::Domain)
    );
}

#[test]
fn checked_wide_arithmetic_never_wraps() {
    assert_eq!(add(HALF - 1, 1), Err(Error::Domain));
    assert_eq!(sub(-HALF, 1), Err(Error::Domain));
    assert_eq!(mul(i128::MAX, 2), Err(Error::Domain));
    assert_eq!(sub(i128::MIN, 1), Err(Error::Domain));
    assert_eq!(add(i128::MAX, 1), Err(Error::Domain));
    assert_eq!(mul(4096, 1024), Ok(1 << 22));
    assert_eq!(mul(4096, 4096), Ok(1 << 24));
    assert_eq!(source_tables::reciprocal_q(1), Ok(7));
    assert_eq!(source_tables::reciprocal_q(2), Ok(8));
    assert_eq!(source_tables::reciprocal_q(3), Ok(8));
    assert_eq!(source_tables::reciprocal_q(768), Ok(16));
    assert_eq!(source_tables::reciprocal_q(1024), Ok(17));
}

#[test]
fn rejected_table_capacity_leaves_no_reservation() {
    let budget = Budget::new(1).unwrap();
    assert!(matches!(
        silu(range(-65, 65), &budget),
        Err(Error::Resource)
    ));
    assert_eq!(budget.used_bytes(), 0);
    assert!(matches!(
        reciprocal(1024, range(64, 65536), &budget),
        Err(Error::Resource)
    ));
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn sealed_gate_identity_binds_domain_public_k_and_mask() {
    let budget = full_budget();
    assert_eq!(source_digest(), source_tables::source_digest());
    {
        let (a, _) = silu(range(-65, 65), &budget).unwrap();
        let (b, _) = silu(range(-64, 65), &budget).unwrap();
        assert_ne!(a.digest(), b.digest());
    }
    {
        // Equal full table bytes and q, different source public k.
        let (a, _) = reciprocal(2, range(64, 128), &budget).unwrap();
        let (b, _) = reciprocal(3, range(64, 128), &budget).unwrap();
        assert_ne!(a.digest(), b.digest());
    }
    {
        let ranges = [range(0, 0); 3];
        let (a, _) = softmax(&ranges, &[true, false, true], &budget).unwrap();
        let (b, _) = softmax(&ranges, &[true, true, false], &budget).unwrap();
        assert_ne!(a.digest(), b.digest());
    }
    assert_eq!(budget.used_bytes(), 0);
}

// Small independent integer controls. These do not substitute for protected
// runtime replay; they pin source order and reject tempting mathematical changes.
fn clear_silu(x: i64) -> (i64, usize, u64) {
    let y = x.div_euclid(64);
    let index = y.unsigned_abs().min(1023) as usize;
    let output =
        (if y >= 0 { i128::from(x) } else { 0 }) - i128::from(source_tables::silu()[index]);
    (y, index, output.rem_euclid(1 << 50) as u64)
}
fn clear_exp(c: usize) -> u64 {
    source_tables::exp0()[c % 256] * source_tables::exp1()[c / 256] / 4096
}
fn clear_softmax(row: &[i64], active: &[bool]) -> (Vec<u64>, u64, u64, Vec<u64>) {
    let maximum = row
        .iter()
        .zip(active)
        .filter(|(_, &bit)| bit)
        .map(|(&x, _)| x)
        .max()
        .unwrap();
    let exps: Vec<_> = row
        .iter()
        .zip(active)
        .map(|(&x, &bit)| {
            if bit {
                clear_exp((maximum - x).min(65535) as usize)
            } else {
                0
            }
        })
        .collect();
    let denominator = exps.iter().sum::<u64>() / 64;
    let inverse = (1 << 18) / denominator;
    let output = exps.iter().map(|e| e * inverse / 4096).collect();
    (exps, denominator, inverse, output)
}

#[test]
fn negative_floor_and_original_input_controls() {
    assert_eq!(clear_silu(-1), (-1, 1, (1 << 50) - 31));
    assert_eq!(clear_silu(-63).0, -1);
    assert_eq!(clear_silu(-64).0, -1);
    assert_eq!(clear_silu(-65).0, -2);
    assert_eq!(clear_silu(-(1 << 37)), (-(1 << 31), 1023, 0));
    assert_eq!(clear_silu(63).2, 63);
    assert_eq!(clear_silu(65).2, 34);
}

#[test]
fn masked_max_and_source_rounded_sum_controls() {
    assert_eq!(clear_exp(0), 4096);
    assert_eq!(
        clear_softmax(&[0], &[true]),
        (vec![4096], 64, 4096, vec![4096])
    );
    assert_eq!(clear_softmax(&[0, 0, 0], &[true; 3]).3, vec![1365; 3]);
    assert_eq!(clear_softmax(&[0, -4096], &[true; 2]).3, vec![3013, 1107]);
    assert_eq!(
        clear_softmax(&[0, 99999, -4096], &[true, false, true]).3,
        vec![3013, 0, 1107]
    );
    assert_eq!(clear_softmax(&[0, -65536], &[true; 2]).3, vec![4096, 0]);
}

#[test]
fn protected_attention_value_opens_only_signed_context() {
    use super::super::cache::{Limits, SourceTableCache};
    let budget = full_budget();
    let cache = SourceTableCache::new(
        [83; 32],
        Limits {
            max_entries: 3,
            max_retained_bytes: super::super::MAX_PLAN_BYTES,
        },
        &budget,
    )
    .unwrap();
    let scores = [0, 99_999, -4096];
    let active = [true, false, true];
    let ranges = [range(-100_000, 100_000); 3];
    let values = [-4096, 8192, 32768, -32768, 4096, -4096];
    let value_range = range(-32768, 32768);
    let (plan, layout) = attention_value_cached(&ranges, &active, 2, value_range, &cache).unwrap();
    assert_eq!(layout.final_outputs, 0..2);
    assert!(layout.intermediates.is_empty());
    let weights = clear_softmax(&scores, &active).3;
    let expected = [0, 1].map(|channel| {
        let dot: i64 = weights
            .iter()
            .zip(values.chunks_exact(2))
            .map(|(&weight, token)| weight as i64 * token[channel])
            .sum();
        dot.rem_euclid(1 << 50) as u64
    });
    assert_eq!(
        protected(&plan, &[scores.as_slice(), &values].concat()),
        expected
    );
    let (split, split_layout) = weighted_values(&active, 2, value_range, &budget).unwrap();
    assert_eq!(layout, split_layout);
    let probabilities: Vec<_> = weights.iter().map(|&weight| weight as i64).collect();
    assert_eq!(
        protected(&split, &[probabilities.as_slice(), &values].concat()),
        expected
    );
    assert!(matches!(
        attention_value_cached(&ranges, &active, 2, range(0, 1 << 48), &cache),
        Err(Error::Domain)
    ));
    let (different_range, _) =
        attention_value_cached(&ranges, &active, 2, range(-32768, 65536), &cache).unwrap();
    assert_ne!(plan.digest(), different_range.digest());
}

#[test]
fn independent_controls_match_frozen_fixtures() {
    let fixture: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../tests/fixtures/fusefss/gate-set/fixtures.json"
    ))
    .unwrap();
    for case in fixture["cases"].as_array().unwrap() {
        match case["gate"].as_str().unwrap() {
            "silu" => {
                let (floor, index, output) = clear_silu(case["args"][0].as_i64().unwrap());
                assert_eq!(
                    serde_json::json!({"floor":floor,"index":index,"output":output}),
                    case["expected"]
                );
            }
            "nexp" => assert_eq!(
                serde_json::json!(clear_exp(case["args"][0].as_u64().unwrap() as usize)),
                case["expected"]
            ),
            "softmax" => {
                let row: Vec<_> = case["args"][0]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|x| x.as_i64().unwrap())
                    .collect();
                let active: Vec<_> = if case["args"][1].is_null() {
                    vec![true; row.len()]
                } else {
                    case["args"][1]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|x| x.as_u64().unwrap() == 1)
                        .collect()
                };
                let (exp, denominator, reciprocal, output) = clear_softmax(&row, &active);
                assert_eq!(
                    serde_json::json!({"exp":exp,"denominator":denominator,"reciprocal":reciprocal,"output":output}),
                    case["expected"]
                );
            }
            _ => {}
        }
    }
}

fn context() -> crate::shared_rescale_reference::Context {
    crate::shared_rescale_reference::Context {
        plan: [71; 32],
        session: [72; 32],
        operation: [73; 32],
        first_tensor_index: 0,
    }
}

/// Test-only coordinator/reconstruction. Production Runtime still owns one role
/// and never receives sibling registers or an unmasked intermediate.
fn protected(plan: &Plan<'_>, inputs: &[i64]) -> Vec<u64> {
    use super::super::runtime::Event;
    const MASK: u64 = (1 << 50) - 1;
    let left: Vec<_> = inputs
        .iter()
        .enumerate()
        .map(|(i, _)| (0x123456789abcd + 91 * i as u64) & MASK)
        .collect();
    let right: Vec<_> = inputs
        .iter()
        .zip(&left)
        .map(|(&x, &share)| (x as u64).wrapping_sub(share) & MASK)
        .collect();
    let mut a = plan.runtime(0, context(), &left).unwrap();
    let mut b = plan.runtime(1, context(), &right).unwrap();
    let mut ea = a.poll().unwrap();
    let mut eb = b.poll().unwrap();
    loop {
        match (ea, eb) {
            (Event::NeedMaterial { pc }, Event::NeedMaterial { pc: other }) => {
                assert_eq!(pc, other);
                let [ma, mb] = plan.issue_step(pc, context()).unwrap();
                ea = a.feed(ma).unwrap();
                eb = b.feed(mb).unwrap();
            }
            (Event::Frame(fa), Event::Frame(fb)) => {
                ea = a.advance(fb.as_bytes()).unwrap();
                eb = b.advance(fa.as_bytes()).unwrap();
            }
            (Event::Output(oa), Event::Output(ob)) => {
                assert!(a.is_consumed() && b.is_consumed());
                assert!(matches!(a.poll(), Err(Error::Consumed)));
                assert!(matches!(b.poll(), Err(Error::Consumed)));
                return oa
                    .shares()
                    .iter()
                    .zip(ob.shares())
                    .enumerate()
                    .map(|(i, (&x, &y))| {
                        let bits = plan.output_bits(i).unwrap();
                        x.wrapping_add(y) & ((1 << bits) - 1)
                    })
                    .collect();
            }
            _ => panic!("public schedules diverged"),
        }
    }
}

#[test]
fn protected_silu_negative_floor_and_original_phi() {
    let budget = full_budget();
    for (bounds, x) in [
        (range(-65, 65), -1),
        (range(-65, 65), -65),
        (range(-65, 65), 65),
        (range(-32768, 32767), -32768),
        (range(-65536, 65535), -65536),
        (range(-65472, 65535), -65472),
    ] {
        let (plan, layout) = silu(bounds, &budget).unwrap();
        let words = protected(&plan, &[x]);
        let (floor, index, output) = clear_silu(x);
        assert_eq!(&words[layout.final_outputs], &[output]);
        for (name, slots) in layout.intermediates {
            let expected = match name {
                "floor" => (floor as u64) & ((1 << plan.output_bits(slots.start).unwrap()) - 1),
                "index" => index as u64,
                _ => unreachable!(),
            };
            assert_eq!(&words[slots], &[expected]);
        }
    }
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn bounded_silu_cached_and_uncached_match_every_frozen_silu_fixture() {
    use super::super::cache::{Limits, SourceTableCache};
    let budget = full_budget();
    let cache = SourceTableCache::new([81; 32], Limits {
        max_entries: 1, max_retained_bytes: super::super::MAX_PLAN_BYTES,
    }, &budget).unwrap();
    let fixture: serde_json::Value = serde_json::from_slice(include_bytes!(
        "../../../tests/fixtures/fusefss/gate-set/fixtures.json"
    )).unwrap();
    for case in fixture["cases"].as_array().unwrap().iter()
        .filter(|case| case["gate"] == "silu")
    {
        let x = case["args"][0].as_i64().unwrap();
        let bounds = range(x, x);
        let (plain, layout) = silu(bounds, &budget).unwrap();
        let (cached, cached_layout) = silu_cached(bounds, &cache).unwrap();
        assert_eq!(plain.digest(), cached.digest());
        assert_eq!(layout, cached_layout);
        let a = protected(&plain, &[x]);
        let b = protected(&cached, &[x]);
        assert_eq!(a, b);
        assert_eq!(a[0], case["expected"]["output"].as_u64().unwrap());
        for (name, slots) in &layout.intermediates {
            let expected = match *name {
                "floor" => case["expected"]["floor"].as_i64().unwrap() as u64
                    & ((1 << plain.output_bits(slots.start).unwrap()) - 1),
                "index" => case["expected"]["index"].as_u64().unwrap(),
                _ => unreachable!(),
            };
            assert_eq!(&a[slots.clone()], &[expected]);
        }
        assert_eq!(plain.code.iter().filter(|op| matches!(op,
            super::super::Instruction::BoundedTableLookup(..))).count(), 1);
        assert!(!plain.code.iter().any(|op| matches!(op,
            super::super::Instruction::Lookup(..))));
    }
    drop(cache);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn bounded_silu_expanded_and_virtual_lanes_keep_original_floor_clamp_and_phi() {
    let budget = full_budget();
    const M: u64 = (1 << 50) - 1;
    let xs = [-(1 << 37), -65, 65, (1 << 37) - 1];
    // Independent fixed endpoint/floor controls. Test-build layout is final,
    // floor, index for each lane, NOT grouped output fields across lanes.
    let expected = [0, 1 << 31, 1023,
        M - 62, u64::from(u32::MAX - 1), 2,
        34, 1, 1,
        (1 << 37) - 1, (1 << 31) - 1, 1023];
    for tensor in [false, true] {
        let (plan, _) = silu(range(-(1 << 37), (1 << 37) - 1), &budget).unwrap();
        let plan = if tensor { plan.repeat_tensor(4) } else { plan.repeat(4) }.unwrap();
        assert_eq!(protected(&plan, &xs), expected);
        let specs: Vec<_> = plan.material_steps().filter_map(|pc|
            plan.bounded_lookup_spec(pc).ok()).collect();
        assert_eq!(specs.len(), 4);
        for i in 0..4 {
            for j in 0..i { assert_ne!(specs[i].digest().unwrap(), specs[j].digest().unwrap()); }
        }
    }
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn protected_nexp_small_integer_control() {
    let budget = full_budget();
    let (plan, layout) = nexp(range(0, 65535), &budget).unwrap();
    let words = protected(&plan, &[257]);
    assert_eq!(&words[layout.final_outputs], &[clear_exp(257)]);
    drop(plan);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn protected_reciprocal_small_integer_control() {
    let budget = full_budget();
    let (plan, layout) = reciprocal(3, range(64, 192), &budget).unwrap();
    let words = protected(&plan, &[192]);
    assert_eq!(&words[layout.final_outputs], &[1365]);
    drop(plan);
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn gate_runtime_wrong_role_and_cancel_burn_state() {
    use super::super::runtime::Event;
    let budget = full_budget();
    {
        let (plan, _) = nexp(range(0, 65535), &budget).unwrap();
        let mut runtime = plan.runtime(0, context(), &[17]).unwrap();
        let pc = match runtime.poll().unwrap() {
            Event::NeedMaterial { pc } => pc,
            _ => panic!("gate must request fresh conversion material"),
        };
        let [correct, wrong] = plan.issue_step(pc, context()).unwrap();
        assert!(matches!(runtime.feed(wrong), Err(Error::Context)));
        assert!(runtime.is_consumed());
        assert!(matches!(runtime.poll(), Err(Error::Consumed)));
        drop(correct);
        let mut cancelled = plan.runtime(1, context(), &[29]).unwrap();
        cancelled.cancel();
        assert!(matches!(cancelled.poll(), Err(Error::Consumed)));
    }
    assert_eq!(budget.used_bytes(), 0);
}

#[test]
fn protected_softmax_masked_max_and_unrenormalized_equal_row() {
    let budget = full_budget();
    for (row, mask) in [
        (vec![0, 99999, -4096], vec![true, false, true]),
        (vec![0, 0, 0], vec![true; 3]),
    ] {
        let ranges: Vec<_> = row.iter().map(|&x| range(x, x)).collect();
        let (plan, layout) = softmax(&ranges, &mask, &budget).unwrap();
        let words = protected(&plan, &row);
        let (exps, denominator, inverse, outputs) = clear_softmax(&row, &mask);
        assert_eq!(&words[layout.final_outputs], outputs);
        for (name, slots) in layout.intermediates {
            let expected = match name {
                "exp" => exps.clone(),
                "denominator" => vec![denominator],
                "reciprocal" => vec![inverse],
                _ => unreachable!(),
            };
            assert_eq!(&words[slots], expected);
        }
    }
    assert_eq!(budget.used_bytes(), 0);
}
