use super::*;

// Workload composition is deliberately TEST ONLY. No geometry/admission API.
fn weighted_source_work<const N: usize>(terms: [(u64, u64); N]) -> Result<u64, Error> {
    terms.into_iter().try_fold(0u64, |sum, (count, rate)| {
        count.checked_mul(rate).and_then(|term| sum.checked_add(term)).ok_or(Error::Bounds)
    })
}

fn local_source_pass(n: u64, b: u64, t: u64) -> Result<u64, Error> {
    let rates = scan_work_rates()?;
    let replacements = b.checked_sub(t).ok_or(Error::Bounds)?;
    weighted_source_work([
        (n, rates.local_k_n), (b, rates.local_k_b),
        (replacements, rates.local_k_r), (t, rates.local_k_t),
    ])
}

#[test]
fn source_work_metadata_is_repeatable_pure_and_preserves_core_rates() {
    // No BlockScan, MatrixScan, source values, graph or state constructed.
    let first = scan_work_rates().unwrap();
    let copied = first;
    assert_eq!(first, copied);
    assert_eq!(first, scan_work_rates().unwrap());
    assert_eq!(first.core_append, pllm_core::integer_bounds::MatrixScan::work_rates().unwrap());
    assert_eq!(first.core_lifecycle,
        pllm_core::integer_bounds::MatrixScan::lifecycle_work_rates().unwrap());
    assert_eq!(first.core_lifecycle.append, first.core_append);
}

#[test]
fn source_work_inventory_checks_sum_product_add_and_conversion_overflow() {
    assert_eq!(source_work_sum([u64::MAX, 1]), Err(Error::Bounds));
    assert_eq!(source_work_sum([0, 0]), Ok(0));
    assert_eq!(source_work_h(u64::MAX, 0, [2]), Err(Error::Bounds));
    assert_eq!(source_work_h(1, u64::MAX, [1]), Err(Error::Bounds));
    // LP64: inventory sum overflows; narrower usize: multiplication overflows.
    // The direct u64 sum assertion above isolates addition on either platform.
    assert_eq!(source_work_h(u64::MAX, 0, [usize::MAX, usize::MAX]), Err(Error::Bounds));
    assert_eq!(source_work_narrow(u128::from(u64::MAX)), Ok(u64::MAX));
    assert_eq!(source_work_narrow(u128::from(u64::MAX).checked_add(1).unwrap()), Err(Error::Bounds));
    // Distinct types are not deduplicated merely because byte extents match.
    assert_eq!(source_work_h(3, 7, [2, 2]), Ok(19));
    assert_eq!(weighted_source_work([(u64::MAX, 2)]), Err(Error::Bounds));
    assert_eq!(weighted_source_work([(1, u64::MAX), (1, 1)]), Err(Error::Bounds));
}

#[test]
fn source_work_zero_occurrences_and_checked_replacement_counts() {
    let r = scan_work_rates().unwrap();
    assert_eq!(weighted_source_work([(0, u64::MAX), (0, r.source_terminal_error)]), Ok(0));
    assert_eq!(local_source_pass(0, 0, 0), Ok(0));
    assert_eq!(local_source_pass(0, 0, 1), Err(Error::Bounds));
    assert_eq!(local_source_pass(0, 2, 3), Err(Error::Bounds));
    // B=T means no replacement, not a phantom next-block constructor.
    assert_eq!(local_source_pass(1, 1, 1),
        weighted_source_work([(1, r.local_k_n), (1, r.local_k_b), (1, r.local_k_t)]));
    assert_eq!(local_source_pass(2, 2, 1), weighted_source_work([
        (2, r.local_k_n), (2, r.local_k_b), (1, r.local_k_r), (1, r.local_k_t),
    ]));
}

#[test]
fn source_work_singleton_nonboundary_boundary_and_adapter_construction_partition() {
    let r = scan_work_rates().unwrap();
    let nonboundary = weighted_source_work([(1, r.local_k_n), (1, r.adapter_append_v)]).unwrap();
    let boundary_final = weighted_source_work([
        (1, r.local_k_n), (1, r.adapter_append_v), (1, r.local_k_b), (1, r.adapter_finish_f),
    ]).unwrap();
    let boundary_replacing = source_work_sum([
        boundary_final, r.local_k_r, r.preflight_p, r.preflight_a, r.adapter_construct_u,
    ]).unwrap();
    assert_eq!(boundary_final.checked_sub(nonboundary),
        Some(source_work_sum([r.local_k_b, r.adapter_finish_f]).unwrap()));
    assert_eq!(boundary_replacing.checked_sub(boundary_final),
        Some(source_work_sum([r.local_k_r, r.preflight_p, r.preflight_a, r.adapter_construct_u]).unwrap()));
    // Synthetic two-block/one-record pass: initial + replacement = B exactly.
    // Each adapter construction has P+A+U; J/S are per source construction.
    let initial = source_work_sum([
        r.preflight_p, r.preflight_a, r.preflight_s, r.source_construct_j, r.adapter_construct_u,
    ]).unwrap();
    let replacement = source_work_sum([r.preflight_p, r.preflight_a, r.adapter_construct_u]).unwrap();
    assert_eq!(source_work_sum([initial, replacement]), weighted_source_work([
        (2, r.preflight_p), (2, r.preflight_a), (1, r.preflight_s),
        (1, r.source_construct_j), (2, r.adapter_construct_u),
    ]));
    // Neither decomposition includes core constructor/finish or backing retirement.
}

#[test]
fn source_work_preflight_a_owns_payload_result_flow_residual_not_adapter_u() {
    use pllm_core::integer_bounds::{Error as K, MatrixScan as CM};
    use std::{convert::Infallible, mem::size_of, ops::ControlFlow};
    type RE<X> = Result<X, Error>;
    type ZE = RE<Infallible>;
    let r = scan_work_rates().unwrap();
    let a = source_work_h(256, 512, [
        size_of::<usize>(), size_of::<Error>(), size_of::<RE<usize>>(),
        size_of::<ControlFlow<ZE, usize>>(), size_of::<ZE>(), size_of::<RE<MatrixScan>>(),
    ]).unwrap();
    let u = source_work_h(8, 64, [
        size_of::<usize>(), size_of::<CM>(), size_of::<MatrixScan>(),
        size_of::<Result<CM, K>>(), size_of::<Result<MatrixScan, K>>(),
        size_of::<RE<MatrixScan>>(),
    ]).unwrap();
    assert_eq!(r.preflight_a, a);
    assert_eq!(r.adapter_construct_u, u);
    // Even zero-sized residual payloads retain their distinct Result/Flow types.
    assert_eq!(source_work_sum([r.preflight_a, r.adapter_construct_u]), source_work_sum([a, u]));
}

#[test]
fn source_work_local_scalar_allowances_and_terminal_distinct_type_union() {
    use std::{convert::Infallible, mem::size_of, ops::ControlFlow};
    type RE<X> = Result<X, Error>;
    type ZE = RE<Infallible>;
    type FE<X> = ControlFlow<ZE, X>;
    let r = scan_work_rates().unwrap();
    let kn = source_work_sum([
        source_work_h(1, 0, [
            size_of::<Pending>(), size_of::<RE<Pending>>(), size_of::<FE<Pending>>(),
            size_of::<Option<&mut MatrixScan>>(), size_of::<RE<&mut MatrixScan>>(),
            size_of::<FE<&mut MatrixScan>>(), size_of::<&mut MatrixScan>(),
            size_of::<FE<()>>(), size_of::<&mut BlockScan>(), size_of::<Option<usize>>(),
        ]).unwrap(),
        source_work_h(2, 0, [size_of::<Option<Pending>>(), size_of::<RE<()>>(), size_of::<Error>()]).unwrap(),
        source_work_h(3, 0, [size_of::<&[i64]>()]).unwrap(),
        source_work_h(32, 0, [size_of::<usize>()]).unwrap(),
        source_work_h(16, 0, [size_of::<bool>()]).unwrap(),
    ]).unwrap();
    assert_eq!(r.local_k_n, kn.checked_add(48).unwrap());
    let kb = source_work_sum([
        source_work_h(1, 0, [
            size_of::<Option<MatrixScan>>(), size_of::<RE<MatrixScan>>(), size_of::<FE<MatrixScan>>(),
            size_of::<MatrixScan>(), size_of::<RE<MatrixCertificate>>(), size_of::<FE<MatrixCertificate>>(),
            size_of::<MatrixCertificate>(), size_of::<Block>(), size_of::<Error>(),
        ]).unwrap(),
        source_work_h(8, 0, [size_of::<usize>()]).unwrap(),
        source_work_h(4, 0, [size_of::<bool>()]).unwrap(),
    ]).unwrap();
    assert_eq!(r.local_k_b, kb.checked_add(16).unwrap());
    let kr = source_work_sum([
        source_work_h(1, 0, [size_of::<RE<MatrixScan>>(), size_of::<FE<MatrixScan>>(),
            size_of::<MatrixScan>(), size_of::<Option<MatrixScan>>()]).unwrap(),
        source_work_h(8, 0, [size_of::<usize>()]).unwrap(),
    ]).unwrap();
    assert_eq!(r.local_k_r, kr.checked_add(8).unwrap());
    let kt = source_work_sum([
        source_work_h(1, 0, [size_of::<BlockScan>(), size_of::<Option<Pending>>(),
            size_of::<RE<Pending>>(), size_of::<FE<Pending>>(), size_of::<Pending>(),
            size_of::<BlockNorms>(), size_of::<RE<BlockNorms>>(), size_of::<RE<()>>(),
            size_of::<FE<()>>(), size_of::<Error>(), size_of::<&BlockNorms>()]).unwrap(),
        source_work_h(8, 0, [size_of::<usize>()]).unwrap(),
        source_work_h(4, 0, [size_of::<bool>()]).unwrap(),
    ]).unwrap();
    assert_eq!(r.local_k_t, kt.checked_add(16).unwrap());
    let union = source_work_h(1, 0, [
        size_of::<Pending>(), size_of::<Option<Pending>>(), size_of::<RE<Pending>>(), size_of::<FE<Pending>>(),
        size_of::<Option<&mut MatrixScan>>(), size_of::<RE<&mut MatrixScan>>(), size_of::<FE<&mut MatrixScan>>(),
        size_of::<&mut MatrixScan>(), size_of::<RE<()>>(), size_of::<FE<()>>(), size_of::<&mut BlockScan>(),
        size_of::<&[i64]>(), size_of::<Error>(), size_of::<Option<usize>>(), size_of::<usize>(), size_of::<bool>(),
        size_of::<Option<MatrixScan>>(), size_of::<RE<MatrixScan>>(), size_of::<FE<MatrixScan>>(), size_of::<MatrixScan>(),
        size_of::<RE<MatrixCertificate>>(), size_of::<FE<MatrixCertificate>>(), size_of::<MatrixCertificate>(),
        size_of::<Block>(), size_of::<BlockScan>(), size_of::<BlockNorms>(), size_of::<RE<BlockNorms>>(), size_of::<&BlockNorms>(),
    ]).unwrap();
    let terminal = union.checked_add(source_work_h(1, 0, [size_of::<ZE>()]).unwrap()).unwrap()
        .checked_mul(32).unwrap().checked_add(64).unwrap();
    assert_eq!(r.source_terminal_error, terminal);
}

#[test]
fn source_work_validation_counts_independent_of_append_and_consuming_finish() {
    use pllm_core::integer_bounds::{Error as K, MatrixCertificate as CC};
    use std::{convert::Infallible, mem::size_of, ops::ControlFlow};
    type E = pllm_core::puma::Error;
    type AC = MatrixCertificate;
    type D = BlockNorms;
    type RE<X> = Result<X, E>;
    type RK<X> = Result<X, K>;
    type ZE = RE<Infallible>;
    type ZK = RK<Infallible>;
    type FE<X> = ControlFlow<ZE, X>;
    type FK<X> = ControlFlow<ZK, X>;
    // Independent absolute oracle: no production inventory helpers or rates.
    let expected_h = [
        size_of::<Block>(), size_of::<AC>(), size_of::<CC>(), size_of::<(usize, usize)>(),
        size_of::<&D>(), size_of::<&Vec<Block>>(), size_of::<&[Block]>(), size_of::<&Block>(),
        size_of::<Option<&Block>>(), size_of::<Option<AC>>(), size_of::<Option<usize>>(),
        size_of::<Option<u128>>(), size_of::<Option<Infallible>>(),
        size_of::<ControlFlow<Option<Infallible>, &Block>>(),
        size_of::<RE<usize>>(), size_of::<RE<()>>(), size_of::<RE<AC>>(),
        size_of::<RE<CC>>(), size_of::<RE<u128>>(), size_of::<RK<usize>>(),
        size_of::<RK<()>>(), size_of::<RK<CC>>(), size_of::<RK<u128>>(),
        size_of::<FE<usize>>(), size_of::<FE<()>>(), size_of::<FE<AC>>(),
        size_of::<FE<CC>>(), size_of::<FE<u128>>(), size_of::<FK<usize>>(),
        size_of::<FK<()>>(), size_of::<FK<CC>>(), size_of::<ZE>(), size_of::<ZK>(),
        size_of::<E>(), size_of::<K>(),
    ].into_iter().try_fold(0u64, |sum, size| {
        sum.checked_add(u64::try_from(size).unwrap())
    }).unwrap();
    let expected_j = [size_of::<usize>(), size_of::<u128>(), size_of::<bool>(), size_of::<()>()]
        .into_iter().try_fold(0u64, |sum, size| {
            sum.checked_add(u64::try_from(size).unwrap())
        }).unwrap();
    let expected_u = 256u64.checked_add(expected_h.checked_mul(64).unwrap()).unwrap()
        .checked_add(expected_j.checked_mul(128).unwrap()).unwrap();
    let expected_two = expected_u.checked_mul(2).unwrap();
    let expected_nine = expected_u.checked_mul(9).unwrap();
    let r = scan_work_rates().unwrap();
    assert_eq!(r.validation_fixed, expected_two);
    assert_eq!(r.validation_record, expected_two);
    assert_eq!(r.validation_block, expected_nine);
    assert_eq!(r.validation_terminal_error, expected_nine);
    assert!(r.validation_fixed > 0);
    assert!(r.validation_record > 0);
    assert!(r.validation_block > 0);
    assert!(r.validation_terminal_error > 0);
    assert_eq!(r.validation_fixed, r.validation_record);
    assert_eq!(r.validation_fixed.checked_mul(9), r.validation_block.checked_mul(2));
    assert_eq!(r.validation_terminal_error, r.validation_block);
    // Caller-supplied synthetic V/Tv/Bv, not inferred from N/B/T or model sets.
    let validation = weighted_source_work([
        (3, r.validation_fixed), (2, r.validation_record), (5, r.validation_block),
    ]).unwrap();
    let local = local_source_pass(7, 2, 1).unwrap();
    assert_eq!(source_work_sum([local, validation]).unwrap().checked_sub(local), Some(validation));
    let finish_boundary = weighted_source_work([(1, r.local_k_t)]).unwrap();
    assert_eq!(source_work_sum([finish_boundary, validation]).unwrap().checked_sub(finish_boundary), Some(validation));
    assert_eq!(weighted_source_work([(0, r.validation_fixed), (0, r.validation_record),
        (0, r.validation_block), (0, r.validation_terminal_error)]), Ok(0));
    // Shared validation is priceable; resident finish ownership is not qualified.
}

#[test]
fn source_work_reserve_failure_has_j_k_without_phantom_pending_or_core_retirement() {
    use std::{collections::TryReserveError, mem::size_of};
    let r = scan_work_rates().unwrap();
    let k = source_work_h(8, 64, [size_of::<TryReserveError>(), size_of::<Error>(),
        size_of::<Vec<Block>>(), size_of::<&mut Vec<Block>>(), size_of::<usize>(), size_of::<bool>()]).unwrap();
    assert_eq!(r.source_construct_reserve_error_k, k);
    let failure = weighted_source_work([
        (1, r.source_construct_j), (1, r.source_construct_reserve_error_k),
        (0, r.source_retire_local.source_shell), (0, r.core_append.retire),
        (0, r.adapter_construct_u),
    ]).unwrap();
    assert_eq!(failure, source_work_sum([r.source_construct_j, k]).unwrap());
}

#[test]
fn source_work_actual_mapper_once_and_retirement_owners_stay_separate() {
    use std::mem::size_of;
    let r = scan_work_rates().unwrap();
    assert_eq!(r.adapter_terminal_error_mapper, source_work_h(4, 16, [
        size_of::<pllm_core::integer_bounds::Error>(), size_of::<Error>(),
    ]).unwrap());
    let failure = weighted_source_work([
        (1, r.adapter_terminal_error_mapper), (1, r.source_terminal_error),
    ]).unwrap();
    assert_eq!(failure.checked_sub(r.source_terminal_error), Some(r.adapter_terminal_error_mapper));
    // A preflight-P failure already owns its mapping; no extra mapper invocation.
    assert_eq!(weighted_source_work([(1, r.preflight_p), (0, r.adapter_terminal_error_mapper)]), Ok(r.preflight_p));
    assert_eq!(r.source_retire_local.source_shell,
        source_work_h(1, 8, [size_of::<Pending>(), size_of::<BlockScan>()]).unwrap());
    assert_eq!(r.source_retire_local.record_shell,
        source_work_h(1, 8, [size_of::<BlockNorms>(), size_of::<Vec<Block>>()]).unwrap());
    assert_eq!(r.source_retire_local.retained_block, source_work_h(1, 0, [size_of::<Block>()]).unwrap());
    // One eventual semantic-block extent per retained block; inner backing only
    // core_append.retire once, never folded into either source shell rate.
    assert_eq!(weighted_source_work([(1, r.source_retire_local.source_shell),
        (1, r.source_retire_local.record_shell), (2, r.source_retire_local.retained_block),
        (1, r.core_append.retire)]), source_work_sum([
            r.source_retire_local.source_shell, r.source_retire_local.record_shell,
            r.source_retire_local.retained_block, r.source_retire_local.retained_block, r.core_append.retire,
        ]));
}

#[test]
fn source_work_installed_replay_qwen_4_plus_2_successful_norm_slice() {
    // Independent pinned Qwen 4+2 geometry, matching the four norm requests in
    // source/compact_publisher_tests.rs. One installed-replay norm pass, not the
    // two-pass projection below or a complete replay-work accounting.
    // Arithmetic only: no scan, model, graph, source values or live quote.
    let counts = |rows: u64, columns: u64, block_rows: u64| {
        assert!(rows > 0 && columns > 0 && block_rows > 0);
        let blocks = rows.checked_sub(1).unwrap().checked_div(block_rows).unwrap()
            .checked_add(1).unwrap();
        let successors = blocks.checked_sub(1).unwrap();
        // Independent row-boundary enumeration includes a partial final block;
        // only nonfinal boundaries construct a successor.
        let mut completed = 0u64;
        let mut replaced = 0u64;
        for row in 1..=rows {
            if row % block_rows == 0 || row == rows {
                completed = completed.checked_add(1).unwrap();
                if row != rows {
                    replaced = replaced.checked_add(1).unwrap();
                }
            }
        }
        assert_eq!((completed, replaced), (blocks, successors));
        let finish_columns = blocks.checked_mul(columns).unwrap();
        let successor_columns = successors.checked_mul(columns).unwrap();
        assert_eq!(finish_columns.checked_sub(successor_columns), Some(columns));
        (rows.checked_mul(columns).unwrap(), rows, blocks, finish_columns,
            successors, successor_columns)
    };
    // Single full/partial block, exact boundary, partial tail and block_rows=1.
    for (geometry, expected) in [
        ((1, 3, 64), (3, 1, 1, 3, 0, 0)),
        ((64, 3, 64), (192, 64, 1, 3, 0, 0)),
        ((128, 3, 64), (384, 128, 2, 6, 1, 3)),
        ((129, 3, 64), (387, 129, 3, 9, 2, 6)),
        ((3, 2, 1), (6, 3, 3, 6, 2, 4)),
    ] {
        assert_eq!(counts(geometry.0, geometry.1, geometry.2), expected);
    }
    let layers = 24u64;
    let mut totals = [0u64; 6];
    for (name, geometry, expected) in [
        ("q.weight", (896, 896, 64), (802_816, 896, 14, 12_544, 13, 11_648)),
        ("k.weight", (128, 896, 64), (114_688, 128, 2, 1_792, 1, 896)),
        ("q.bias", (896, 1, 64), (896, 896, 14, 14, 13, 13)),
        ("k.bias", (128, 1, 64), (128, 128, 2, 2, 1, 1)),
    ] {
        let actual = counts(geometry.0, geometry.1, geometry.2);
        assert_eq!(actual, expected, "{name}");
        for (total, count) in totals.iter_mut().zip([
            actual.0, actual.1, actual.2, actual.3, actual.4, actual.5,
        ]) {
            *total = total.checked_add(count.checked_mul(layers).unwrap()).unwrap();
        }
    }
    let [n, rows, b, cf, s, cs] = totals;
    assert_eq!(totals, [22_044_672, 49_152, 768, 344_448, 672, 301_392]);
    let records = 4u64.checked_mul(layers).unwrap();
    assert_eq!(b.checked_sub(records), Some(s));
    // Initial constructors' columns are excluded from successor initialization.
    let initial_columns = (896u64 + 896 + 1 + 1).checked_mul(layers).unwrap();
    assert_eq!(cf.checked_sub(initial_columns), Some(cs));

    let r = scan_work_rates().unwrap();
    let q = r.core_append;
    let l = r.core_lifecycle;
    assert_eq!(l.append, q); // Same append rates, not a second append charge.
    let singleton_and_row_close = weighted_source_work([
        (n, r.local_k_n), (n, r.adapter_append_v),
        (n, q.append_entry), (n, q.value), (rows, q.completed_row),
    ]).unwrap();
    // Conservative LP64 audit floor for these five terms, not an exact rate
    // snapshot, physical byte measurement or admission/budget threshold.
    #[cfg(target_pointer_width = "64")]
    assert!(singleton_and_row_close >= 82_875_949_056);
    let inner_finish_and_push = weighted_source_work([
        (b, r.local_k_b), (b, r.adapter_finish_f), (b, l.finish),
        (cf, l.finish_column),
    ]).unwrap();
    let successors = weighted_source_work([
        (s, r.local_k_r), (s, r.preflight_p), (s, r.preflight_a),
        (s, r.adapter_construct_u), (s, l.construct), (cs, l.initialize_column),
    ]).unwrap();
    let successful_norm_slice = weighted_source_work([
        (1, singleton_and_row_close), (1, inner_finish_and_push), (1, successors),
    ]).unwrap();
    assert_eq!(successful_norm_slice, weighted_source_work([
        (n, r.local_k_n), (n, r.adapter_append_v),
        (n, q.append_entry), (n, q.value), (rows, q.completed_row),
        (b, r.local_k_b), (b, r.adapter_finish_f), (b, l.finish),
        (cf, l.finish_column), (s, r.local_k_r),
        (s, r.preflight_p), (s, r.preflight_a), (s, r.adapter_construct_u),
        (s, l.construct), (cs, l.initialize_column),
    ]).unwrap());
    // Deliberately EXCLUDED: initial source/adapter/core constructors and their
    // preflights/column initialization; outer source finish and validation;
    // all retirement, refusal/error/terminal paths and extra bounded guards.
    // Also excluded: other replay paths (tensor/gamma conversion, records/maps,
    // comparisons/clones, digest/file work, caller propagation and cleanup).
    // Logical source-work slice only: no live quote/slopes/caps, complete replay
    // cost, funding, admission, activation or security claim.
    println!("INSTALLED_REPLAY_NORM layers={layers} T={records} N={n} R={rows} B={b} Cf={cf} S={s} Cs={cs}");
    println!("singleton_and_row_close={singleton_and_row_close}");
    println!("inner_finish_and_push={inner_finish_and_push}");
    println!("successors={successors}");
    println!("successful_norm_slice={successful_norm_slice}");
}

#[test]
fn source_projection1_successful_norm_component() {
    // Generic Q/K-and-bias-like geometry only: no checkpoint binding, selected
    // source bias/dimensions, model count or actual call-graph claim.
    let mut t = 0u64;
    let mut n = 0u64;
    let mut rows_total = 0u64;
    let mut b = 0u64;
    let mut columns_total = 0u64;
    for (rows, columns, block_rows) in [
        (896u64, 896u64, 64u64), (128, 896, 64), (896, 1, 64), (128, 1, 64),
    ] {
        assert!(block_rows > 0);
        let blocks = rows.checked_add(block_rows.checked_sub(1).unwrap()).unwrap()
            .checked_div(block_rows).unwrap();
        t = t.checked_add(1).unwrap();
        n = n.checked_add(rows.checked_mul(columns).unwrap()).unwrap();
        rows_total = rows_total.checked_add(rows).unwrap();
        b = b.checked_add(blocks).unwrap();
        columns_total = columns_total.checked_add(blocks.checked_mul(columns).unwrap()).unwrap();
    }
    let groups = 24u64;
    let t = t.checked_mul(groups).unwrap();
    let n = n.checked_mul(groups).unwrap();
    let rows_total = rows_total.checked_mul(groups).unwrap();
    let b = b.checked_mul(groups).unwrap();
    let columns_total = columns_total.checked_mul(groups).unwrap();
    let replacements = b.checked_sub(t).unwrap();
    assert_eq!((t, n, rows_total, b, columns_total, replacements),
        (96, 22_044_672, 49_152, 768, 344_448, 672));
    // Stipulated validation scenario, not inferred operational invocation counts.
    let v = t.checked_mul(11).unwrap();
    let tv = v;
    let bv = b.checked_mul(11).unwrap();
    assert_eq!((v, tv, bv), (1056, 1056, 8448));
    let two_t = t.checked_mul(2).unwrap();
    let two_n = n.checked_mul(2).unwrap();
    let two_r = rows_total.checked_mul(2).unwrap();
    let two_b = b.checked_mul(2).unwrap();
    let two_l = columns_total.checked_mul(2).unwrap();
    let two_replacements = replacements.checked_mul(2).unwrap();
    let p_count = two_b.checked_add(two_t).unwrap().checked_add(tv).unwrap();
    assert_eq!(p_count, 2784);
    let r = scan_work_rates().unwrap();
    let q = r.core_append;
    let l = r.core_lifecycle;
    assert_eq!(l.append, q); // Re-export equality, never add append twice.
    let core_append_retire = weighted_source_work([
        (two_n, q.append_entry), (two_n, q.value),
        (two_r, q.completed_row), (two_b, q.retire),
    ]).unwrap();
    let core_lifecycle = weighted_source_work([
        (two_b, l.construct), (two_l, l.initialize_column),
        (two_b, l.finish), (two_l, l.finish_column),
    ]).unwrap();
    let preflight = weighted_source_work([
        (p_count, r.preflight_p), (two_b, r.preflight_a), (two_t, r.preflight_s),
    ]).unwrap();
    let construction_adapter = weighted_source_work([
        (two_t, r.source_construct_j), (two_b, r.adapter_construct_u),
        (two_n, r.adapter_append_v), (two_b, r.adapter_finish_f),
    ]).unwrap();
    let source_local = weighted_source_work([
        (two_n, r.local_k_n), (two_b, r.local_k_b),
        (two_replacements, r.local_k_r), (two_t, r.local_k_t),
    ]).unwrap();
    let validation = weighted_source_work([
        (v, r.validation_fixed), (tv, r.validation_record), (bv, r.validation_block),
    ]).unwrap();
    // Projection assumes two produced norm sets. Other clones/maps are NOT free.
    let source_retire = weighted_source_work([
        (two_t, r.source_retire_local.source_shell),
        (two_t, r.source_retire_local.record_shell),
        (two_b, r.source_retire_local.retained_block),
    ]).unwrap();
    let successful_n_component = weighted_source_work([
        (1, core_append_retire), (1, core_lifecycle), (1, preflight),
        (1, construction_adapter), (1, source_local), (1, validation), (1, source_retire),
    ]).unwrap();
    let flattened = weighted_source_work([
        (two_n, q.append_entry), (two_n, q.value), (two_r, q.completed_row), (two_b, q.retire),
        (two_b, l.construct), (two_l, l.initialize_column), (two_b, l.finish), (two_l, l.finish_column),
        (p_count, r.preflight_p), (two_b, r.preflight_a), (two_t, r.preflight_s),
        (two_t, r.source_construct_j), (two_b, r.adapter_construct_u),
        (two_n, r.adapter_append_v), (two_b, r.adapter_finish_f),
        (two_n, r.local_k_n), (two_b, r.local_k_b), (two_replacements, r.local_k_r), (two_t, r.local_k_t),
        (v, r.validation_fixed), (tv, r.validation_record), (bv, r.validation_block),
        (two_t, r.source_retire_local.source_shell), (two_t, r.source_retire_local.record_shell),
        (two_b, r.source_retire_local.retained_block),
        // Successful projection ONLY: all failure/reserve/mapper/terminal extras zero.
        (0, q.terminal_error), (0, l.construct_error), (0, l.finish_error),
        (0, r.source_construct_reserve_error_k), (0, r.adapter_terminal_error_mapper),
        (0, r.validation_terminal_error), (0, r.source_terminal_error),
    ]).unwrap();
    assert_eq!(successful_n_component, flattened);
    // Logical source-work units, NOT physical bytes/CPU/RSS or a budget-fit claim.
    // EXCLUDED: quote-helper evaluation, map+key work, caller propagation,
    // equality, extra clones, C-G-R-F stream, digest/file work, terminal cleanup,
    // original ledger debt. No funding, admission, security or activation claim.
    println!("GEOMETRY groups={groups} T={t} N={n} R={rows_total} B={b} L={columns_total} replacements={replacements} V={v} Tv={tv} Bv={bv}");
    println!("core_append_retire={core_append_retire}");
    println!("core_lifecycle={core_lifecycle}");
    println!("preflight={preflight}");
    println!("construction_adapter={construction_adapter}");
    println!("source_local={source_local}");
    println!("validation={validation}");
    println!("source_retire={source_retire}");
    println!("successful_N_COMPONENT={successful_n_component}");
}

#[test]
fn storage_hull_covers_admissible_column_block_and_tail_boundaries() {
    for columns in [1usize, pllm_core::integer_bounds::MAX_COLUMNS] {
        let hull = BlockScan::storage_hull_bytes(columns).unwrap();
        for block_rows in [1usize, 128] {
            for blocks in [1usize, MAX_BLOCKS] {
                let full_rows = blocks * block_rows;
                assert!(BlockScan::payload_bytes(full_rows, columns, block_rows).unwrap() <= hull);
                // A partial final block still retains the same block count.
                let tail_rows = full_rows - (block_rows - 1);
                assert_eq!(tail_rows.div_ceil(block_rows), blocks);
                assert!(BlockScan::payload_bytes(tail_rows, columns, block_rows).unwrap() <= hull);
            }
        }
        assert_eq!(BlockScan::payload_bytes(129, columns, 129), Err(Error::Shape));
        assert_eq!(BlockScan::payload_bytes(MAX_BLOCKS + 1, columns, 1), Err(Error::Bounds));
    }
}

#[test]
fn storage_hull_large_vocabulary_is_not_square_geometry_admission() {
    let hull = BlockScan::storage_hull_bytes(151_936).unwrap();
    assert_eq!(151_936usize.div_ceil(64), 2374);
    assert!(BlockScan::payload_bytes(151_936, 896, 64).unwrap() <= hull);
    // Adapter column validation precedes source block-count validation.
    assert_eq!(BlockScan::payload_bytes(151_936, 151_936, 1), Err(Error::Shape));
    assert_eq!(BlockScan::payload_bytes(1, 16_385, 1), Err(Error::Shape));
    assert_eq!(BlockScan::payload_bytes(0, 16_385, 1), Err(Error::Shape));
}

#[test]
fn storage_hull_zero_refuses_and_huge_column_bounds_clamp_safely() {
    assert_eq!(BlockScan::storage_hull_bytes(0), Err(Error::Bounds));
    let maximum = BlockScan::storage_hull_bytes(pllm_core::integer_bounds::MAX_COLUMNS).unwrap();
    assert_eq!(BlockScan::storage_hull_bytes(usize::MAX), Ok(maximum));
    let fixed = STORAGE_HULL_FIXED_BYTES.unwrap();
    assert_eq!(
        BlockScan::storage_hull_bytes(1),
        Ok(MatrixScan::payload_bytes(1, 1).unwrap() + fixed)
    );
    assert_eq!(
        maximum,
        MatrixScan::payload_bytes(1, pllm_core::integer_bounds::MAX_COLUMNS).unwrap() + fixed
    );
    assert!(fixed >= MAX_BLOCKS * std::mem::size_of::<Block>());
    // One record backing, one maximum column backing, plus typed controls;
    // neither the vocabulary square nor four heap copies enter this hull.
    assert!(maximum < MAX_METADATA_BYTES);
}

#[test]
fn storage_hull_private_const_calculator_propagates_multiply_and_add_overflow() {
    const MULTIPLY_OVERFLOW: Option<usize> = storage_hull_fixed_bytes(usize::MAX);
    // Multiplication fits, leaving fewer than sizeof(Block) bytes; typed
    // controls then overflow checked addition. Both evaluations are const.
    const ADD_OVERFLOW: Option<usize> =
        storage_hull_fixed_bytes(usize::MAX / std::mem::size_of::<Block>());
    assert_eq!(MULTIPLY_OVERFLOW, None);
    assert_eq!(ADD_OVERFLOW, None);
    assert_eq!(storage_hull_fixed_bytes(MAX_BLOCKS), STORAGE_HULL_FIXED_BYTES);
}

#[test]
fn block_capacity_check_exact_excess_and_overflow_are_pure_arithmetic() {
    let block_bytes = std::mem::size_of::<Block>();
    assert_eq!(check_block_capacity(0, 0), Ok(()));
    assert_eq!(check_block_capacity(3, 3 * block_bytes), Ok(()));
    assert_eq!(check_block_capacity(3, 3 * block_bytes - 1), Err(Error::Allocation));
    assert_eq!(check_block_capacity(4, 3 * block_bytes), Err(Error::Allocation));
    assert_eq!(
        check_block_capacity(usize::MAX / block_bytes + 1, usize::MAX),
        Err(Error::Bounds)
    );
    // Arithmetic refusal coverage, not evidence an allocator overreserved.
}

#[test]
fn block_scan_constructors_keep_actual_block_capacity_within_quoted_allowance() {
    for (rows, columns, block_rows) in [(1usize, 1, 1), (7, 5, 3), (6, 2, 2)] {
        let scan = BlockScan::new(rows, columns, block_rows).unwrap();
        let blocks = &scan.0.as_ref().unwrap().blocks;
        let planned = rows.div_ceil(block_rows);
        let allowance = planned.checked_mul(std::mem::size_of::<Block>()).unwrap();
        let actual = blocks.capacity().checked_mul(std::mem::size_of::<Block>()).unwrap();
        assert!(blocks.is_empty());
        assert!(blocks.capacity() >= planned);
        assert!(actual <= allowance);
    }
}

#[test]
fn block_scan_constructor_preserves_geometry_refusal_before_reservation() {
    for (rows, columns, block_rows) in [
        (0, 1, 1),
        (1, 1, 0),
        (1, 0, 1),
        (1, 16_385, 1),
        (MAX_BLOCKS + 1, 1, 1),
        (usize::MAX, 2, 1),
    ] {
        let expected = BlockScan::payload_bytes(rows, columns, block_rows).unwrap_err();
        assert!(matches!(expected, Error::Bounds | Error::Shape));
        assert!(matches!(BlockScan::new(rows, columns, block_rows), Err(error) if error == expected));
    }
}

#[test]
fn import_envelope_legacy_empty_and_exact_geometry_agree() {
    assert_eq!(
        import_envelope(&SourceNorms::new()).unwrap(),
        ImportEnvelope::default()
    );
    assert_eq!(
        requests_envelope(&BTreeMap::new()).unwrap(),
        ImportEnvelope::default()
    );
    let mut scan = BlockScan::new(7, 5, 3).unwrap();
    scan.append(0, &[1; 35]).unwrap();
    let key = "q.weight".to_owned();
    let records = BTreeMap::from([(key.clone(), scan.finish().unwrap())]);
    let planned = BTreeMap::from([(key, (7, 5, 3))]);
    let actual = import_envelope(&records).unwrap();
    assert_eq!(actual, requests_envelope(&planned).unwrap());
    assert_eq!(
        actual.total_bytes,
        4 * actual.retained_bytes
            + actual.request_bytes
            + actual.largest_scan_bytes
            + actual.largest_output_bytes
    );
}

#[test]
fn import_envelope_wide_columns_outweigh_four_record_copies() {
    let mut scan = BlockScan::new(1, 16_384, 1).unwrap();
    for offset in (0..16_384).step_by(128) {
        scan.append(offset, &[0; 128]).unwrap();
    }
    let records = BTreeMap::from([("q.weight".to_owned(), scan.finish().unwrap())]);
    let envelope = import_envelope(&records).unwrap();
    assert!(envelope.largest_scan_bytes >= 16_384 * std::mem::size_of::<u128>());
    assert!(envelope.largest_scan_bytes > 4 * metadata_bytes(&records).unwrap());
    assert!(envelope.total_bytes <= MAX_METADATA_BYTES);
}

#[test]
fn import_envelope_maximum_shapes_and_aggregate_limit() {
    let maximum_columns = BTreeMap::from([("q.weight".to_owned(), (128, 16_384, 128))]);
    assert!(requests_envelope(&maximum_columns).unwrap().total_bytes <= MAX_METADATA_BYTES);
    // Individually valid scan geometry can exceed the combined owner envelope.
    assert!(BlockScan::payload_bytes(4096 * 128, 16_384, 128).is_ok());
    let maximum_both = BTreeMap::from([("q.weight".to_owned(), (4096 * 128, 16_384, 128))]);
    assert!(requests_envelope(&maximum_both).is_err());
    let repeated: BTreeMap<_, _> = (0..4)
        .map(|i| (format!("q{i}.weight"), (128, 16_384, 128)))
        .collect();
    let envelope = requests_envelope(&repeated).unwrap();
    // Independent source scans are sequential, not four simultaneous scratch sets.
    assert_eq!(
        envelope.largest_scan_bytes,
        requests_envelope(&maximum_columns)
            .unwrap()
            .largest_scan_bytes
    );
    let too_many: BTreeMap<_, _> = (0..1024)
        .map(|i| (format!("q{i}.weight"), (1, 1, 1)))
        .collect();
    assert!(requests_envelope(&too_many).is_err());
}

#[test]
fn import_envelope_rejects_overflow_and_hidden_capacity_before_clone() {
    for geometry in [
        (usize::MAX, 16_384, 128),
        (128, usize::MAX, 128),
        (128, 16_384, 0),
        (128, 16_385, 128),
        (4097, 1, 1),
    ] {
        assert!(requests_envelope(&BTreeMap::from([("q".to_owned(), geometry)])).is_err());
    }
    let mut scan = BlockScan::new(1, 1, 1).unwrap();
    scan.append(0, &[1]).unwrap();
    let mut records = BTreeMap::from([("q".to_owned(), scan.finish().unwrap())]);
    records
        .values_mut()
        .next()
        .unwrap()
        .blocks
        .reserve_exact(MAX_METADATA_BYTES / 48);
    assert!(import_envelope(&records).is_err());
    let mut key = String::with_capacity(MAX_METADATA_BYTES);
    key.push('q');
    assert!(requests_envelope(&BTreeMap::from([(key, (1, 1, 1))])).is_err());
}

#[test]
fn source_norm_blocks_stream_exact_statistics_and_partial_tail() {
    let values: Vec<_> = (0..35).map(|i| i as i64 % 11 - 5).collect();
    for chunk in [1, 2, 7, 11, 35] {
        let mut scan = BlockScan::new(7, 5, 3).unwrap();
        for (index, part) in values.chunks(chunk).enumerate() {
            scan.append(index * chunk, part).unwrap();
        }
        let actual = scan.finish().unwrap();
        assert_eq!(actual.geometry(), (7, 5, 3));
        for (index, block) in values.chunks(15).enumerate() {
            let expected = MatrixCertificate {
                rows: block.len() / 5,
                columns: 5,
                maximum_row_l1: block
                    .chunks(5)
                    .map(|row| row.iter().map(|v| v.unsigned_abs() as u128).sum())
                    .max()
                    .unwrap(),
                maximum_column_l1: (0..5)
                    .map(|column| {
                        block
                            .iter()
                            .skip(column)
                            .step_by(5)
                            .map(|v| v.unsigned_abs() as u128)
                            .sum()
                    })
                    .max()
                    .unwrap(),
                frobenius_squared: block
                    .iter()
                    .map(|v| (v.unsigned_abs() as u128).pow(2))
                    .sum(),
            };
            assert_eq!(actual.block(index * 3, block.len() / 5), Some(expected));
        }
        let encoded = serde_json::to_vec(&actual).unwrap();
        let decoded: BlockNorms = serde_json::from_slice(&encoded).unwrap();
        assert_eq!(actual, decoded);
        assert!(actual.block(1, 3).is_none());
        assert!(actual.block(0, 2).is_none());
        assert!(actual.validate(5, 7).is_err());
    }
}

#[test]
fn source_norm_blocks_failures_retire_ordered_scan_and_bound_allocations() {
    for (offset, values) in [(1, vec![1]), (0, vec![]), (0, vec![1; 7])] {
        let mut scan = BlockScan::new(2, 3, 1).unwrap();
        assert!(scan.append(offset, &values).is_err());
        assert!(scan.append(0, &[1]).is_err());
        assert!(scan.finish().is_err());
    }
    let mut scan = BlockScan::new(2, 3, 1).unwrap();
    scan.append(0, &[1; 6]).unwrap();
    assert!(scan.append(6, &[1]).is_err());
    assert!(scan.finish().is_err());
    assert!(BlockScan::new(2, 3, 0).is_err());
    assert!(BlockScan::new(4097, 3, 1).is_err());
    assert!(BlockScan::new(128, 16385, 128).is_err());
    // The scan retains column totals, never the complete source block.
    assert!(BlockScan::payload_bytes(896, 896, 64).unwrap() < 20_000);
}

#[test]
fn source_norm_blocks_reject_substituted_geometry_and_unknown_metadata() {
    let mut scan = BlockScan::new(2, 3, 2).unwrap();
    scan.append(0, &[1; 6]).unwrap();
    let norms = scan.finish().unwrap();
    for field in ["rows", "columns", "block_rows"] {
        let mut json = serde_json::to_value(&norms).unwrap();
        json[field] = serde_json::json!(0);
        let changed: BlockNorms = serde_json::from_value(json).unwrap();
        assert!(changed.validate(2, 3).is_err());
    }
    let mut json = serde_json::to_value(&norms).unwrap();
    json["ignored"] = serde_json::json!(true);
    assert!(serde_json::from_value::<BlockNorms>(json).is_err());
}

fn request_op(id: &str, operator: Op, inputs: &[&str], shape: &[u64]) -> ModelOperation {
    ModelOperation {
        id: id.into(), operator, layer: None, state_kind: None,
        inputs: inputs.iter().map(|s| (*s).into()).collect(),
        output_shape: shape.to_vec(), attributes: serde_json::json!({}),
    }
}

fn request_graph(operations: Vec<ModelOperation>) -> DecoderGraph {
    DecoderGraph {
        mode: pllm_models::DecoderMode::Prefill, batch: 1, query_sequence: 1,
        maximum_key_sequence: 1, operations, state_inputs: vec![], state_outputs: vec![], output: String::new(),
    }
}

fn request_fixture() -> DecoderGraph {
    let input = request_op("input", Op::GeluErf, &[], &[1, 5]);
    let mut linear = request_op("linear", Op::Linear, &["input"], &[1, 6]);
    linear.attributes = serde_json::json!({"weight":"w", "bias":"b"});
    let reshape = request_op("reshape", Op::Reshape, &["linear"], &[1, 1, 2, 3]);
    let rotary = request_op("rotary", Op::RotaryEmbedding, &["reshape"], &[1, 1, 2, 3]);
    request_graph(vec![input, linear, reshape, rotary])
}

fn compare_requests(graph: &DecoderGraph) -> Result<BTreeMap<String, (usize, usize, usize)>, Error> {
    let before = graph.clone();
    let flat = flat_requests_tests::candidate_for_parity(graph);
    let legacy = requests(graph);
    let funded = requests_funded(graph);
    assert_eq!(funded, legacy);
    flat_requests_tests::assert_sorted_parity(flat, &funded);
    assert_eq!(graph, &before);
    funded
}

#[test]
fn funded_reverse_typed_formula() {
    use std::{collections::TryReserveError, mem::size_of};
    // Independent absolute oracle: actual types, no production arithmetic or
    // rate helpers. Small bounds make ordinary oracle arithmetic safe.
    type RC = (usize, usize, usize, usize, Link, MemoState, Result<usize, ResolveError>);
    for (n, max_id) in [(0usize, 0usize), (1, 9), (7, 257)] {
        let q = n;
        let h = n + 2 * q;
        let d = n * h;
        let p = n + q;
        let l = size_of::<Link>();
        let m = size_of::<MemoState>();
        let u = size_of::<usize>();
        let backings = n * (l + m + u);
        let a = backings + n*m + (n+q)*m + n*(m+u+l) + n*(u+m) + n*l;
        let push_headers = 2*n*(size_of::<Vec<Link>>() + size_of::<Vec<MemoState>>() + size_of::<Vec<usize>>());
        let builder_header_reads = n * size_of::<Vec<Link>>();
        let search = size_of::<SearchCtl<'static>>();
        let build = size_of::<BuildCtl>();
        let fill = size_of::<FillCtl>();
        let rc = size_of::<RC>();
        let reservation_common = u + size_of::<Result<(), TryReserveError>>() + size_of::<Result<ScratchBuffers, Error>>();
        let reservation = [
            size_of::<Vec<Link>>() + reservation_common,
            size_of::<Vec<MemoState>>() + reservation_common,
            size_of::<Vec<usize>>() + reservation_common,
        ];
        let cleanup = size_of::<[usize; 3]>() + size_of::<Error>() + size_of::<Result<(), Error>>();
        let control = |extent: usize, events: usize, instances: usize| {
            events * (1 + 2*extent) + 2*instances*extent
        };
        let search_work = control(search, h + (d+h) + d+d+d+d+d + h+h, h);
        let build_work = control(build, 1 + (n+1) + n+n+n+n+n+n+n+n + 1, 1);
        let fill_work = control(fill, 3 + (3*n+3) + 3*n + 3*n + 3, 3);
        let resolver_work = control(rc, 2*q + 2*q + 2*p + 5*n + (n+q) + 3*n + q+q, q);
        let expected_work = a + push_headers + builder_header_reads + 2*max_id*d
            + (n+d)*size_of::<ModelOperation>() + 2*d*size_of::<&str>()
            + n*size_of::<String>() + backings
            + search_work + build_work + fill_work + resolver_work
            + control(size_of::<FundedQuery<'static>>(), 2, 1)
            + control(cleanup, 3+1+1, 1)
            + reservation.into_iter().map(|s| control(s, 1+1+1+1+1+1, 1)).sum::<usize>();
        let quote = funded_reverse_quote(n, max_id).unwrap();
        assert_eq!((quote.searches, quote.inspections, quote.probes), (h, d, p));
        assert_eq!(quote.scratch_bytes, size_of::<ScratchBuffers>() + backings);
        assert_eq!(quote.peak_bytes, quote.scratch_bytes + size_of::<FundedQuery<'static>>()
            + search + build + 3*fill + rc + reservation.into_iter().sum::<usize>() + cleanup);
        assert_eq!(quote.work, u64::try_from(expected_work).unwrap());
    }
}

#[test]
fn funded_reverse_zero_and_exact_capacity() {
    for n in [0usize, 1, 3, 17] {
        let buffers = ScratchBuffers::new(n, None).unwrap();
        assert_eq!([buffers.links.capacity(), buffers.memo.capacity(), buffers.path.capacity()], [n; 3]);
        assert_eq!([buffers.links.len(), buffers.memo.len(), buffers.path.len()], [n; 3]);
        assert!(buffers.links.iter().all(|v| *v == Link::Reject));
        assert!(buffers.memo.iter().all(|v| *v == MemoState::Unseen));
        assert!(buffers.path.iter().all(|v| *v == 0));
    }
    let quote = funded_reverse_quote(0, 0).unwrap();
    assert_eq!(quote.scratch_bytes, std::mem::size_of::<ScratchBuffers>());
    assert_eq!((quote.searches, quote.inspections, quote.probes), (0, 0, 0));
    assert!(quote.work > 0); // vector/control lifecycle, not phantom backing
    assert_eq!(funded_reverse_quote(0, usize::MAX), Err(Error::Bounds));
}

#[test]
fn funded_reverse_overflow() {
    assert_eq!(reverse_sum([usize::MAX, 1]), Err(Error::Bounds));
    assert_eq!(reverse_mul(usize::MAX, 2), Err(Error::Bounds));
    assert_eq!(reverse_control(usize::MAX, usize::MAX, usize::MAX), Err(Error::Bounds));
    for (n, l) in [(usize::MAX, 0), (usize::MAX / 3, 1), (1, usize::MAX)] {
        assert_eq!(funded_reverse_quote(n, l), Err(Error::Bounds));
    }
    // D overflow after H fits; no huge arrays or reserve attempts.
    let n = usize::MAX / 4;
    assert!(n.checked_mul(3).is_some());
    assert!(n.checked_mul(n.checked_mul(3).unwrap()).is_none());
    assert_eq!(funded_reverse_quote(n, 1), Err(Error::Bounds));
}

#[test]
fn funded_reverse_last_duplicate_and_long_ids() {
    let mut graph = request_fixture();
    let mut last = graph.operations[1].clone();
    last.attributes = serde_json::json!({"weight":"last"});
    graph.operations.push(last);
    let long = "same-prefix-".repeat(1024);
    graph.operations[2].id = long.clone();
    graph.operations[3].inputs[0] = long.clone();
    graph.operations.push(request_op(&(long + "different"), Op::Tanh, &[], &[]));
    assert_eq!(reverse_lookup(&graph.operations, "linear"), Some(4));
    assert_eq!(compare_requests(&graph).unwrap(), BTreeMap::from([("last".into(), (6, 5, 3))]));
}

#[test]
fn funded_reverse_unreachable_missing_unsupported_and_cycles() {
    let mut graph = request_fixture();
    graph.operations.extend([
        request_op("missing", Op::Reshape, &["absent"], &[]),
        request_op("unsupported", Op::Tanh, &[], &[]),
        request_op("cycle-a", Op::Reshape, &["cycle-b"], &[]),
        request_op("cycle-b", Op::RmsNorm, &["cycle-a"], &[]),
        request_op("empty-transform", Op::RmsNorm, &[], &[]),
        request_op("bad-linear", Op::Linear, &[], &[]),
    ]);
    let mut scratch = ScratchBuffers::new(graph.operations.len(), None).unwrap();
    scratch.build_links(&graph.operations);
    assert_eq!(scratch.links[4], Link::Reject);
    assert_eq!(scratch.links[5], Link::Reject);
    assert_eq!(scratch.links[6], Link::Next(7));
    assert_eq!(scratch.links[7], Link::Next(6));
    assert_eq!(scratch.links[8], Link::Reject);
    assert_eq!(scratch.links[9], Link::Terminal); // no eager Linear validation
    assert_eq!(compare_requests(&graph).unwrap(), BTreeMap::from([
        ("b".into(), (6, 1, 3)), ("w".into(), (6, 5, 3)),
    ]));
}

#[test]
fn funded_reverse_reached_failure_and_mixed_precedence() {
    for operator in [Op::GeluErf, Op::Tanh, Op::AttentionMask, Op::RotaryEmbedding] {
        let mut graph = request_fixture();
        graph.operations[2].operator = operator;
        // A rotary-kind predecessor also emits, but cannot be traversed as a
        // projection transform by the following rotary.
        assert_eq!(compare_requests(&graph), Err(Error::Binding));
    }
    let mut graph = request_fixture();
    graph.operations[2].inputs[0] = "absent".into();
    assert_eq!(compare_requests(&graph), Err(Error::Binding));
    graph.operations[2].inputs[0] = "reshape".into();
    assert_eq!(compare_requests(&graph), Err(Error::Binding));
    graph.operations[3].output_shape.clear();
    assert_eq!(compare_requests(&graph), Err(Error::Shape)); // rank before cycle
    graph.operations[3].output_shape = vec![1, 1, 1, 0];
    graph.operations[3].inputs.clear();
    assert_eq!(compare_requests(&graph), Err(Error::Binding)); // first input before width validity
    graph = request_fixture();
    graph.operations[1].attributes = serde_json::json!({});
    graph.operations[1].inputs.clear();
    graph.operations[1].output_shape.clear();
    assert_eq!(compare_requests(&graph), Err(Error::Binding)); // weight first
    graph.operations[1].attributes = serde_json::json!({"weight":"w"});
    assert_eq!(compare_requests(&graph), Err(Error::Binding)); // input before rows
    graph.operations[1].inputs.push("input".into());
    assert_eq!(compare_requests(&graph), Err(Error::Shape));
    graph.operations[1].output_shape.push(5);
    graph.operations[0].output_shape.clear();
    assert_eq!(compare_requests(&graph), Err(Error::Shape)); // columns before divisibility
    graph.operations[0].output_shape.push(5);
    assert_eq!(compare_requests(&graph), Err(Error::Shape)); // divisibility before payload
    graph.operations[1].output_shape[0] = 6;
    graph.operations[3].output_shape[3] = 0;
    assert_eq!(compare_requests(&graph), Err(Error::Shape)); // payload rejects zero width
}

#[test]
fn funded_reverse_shared_chains() {
    let mut graph = request_fixture();
    let norm = request_op("norm", Op::RmsNorm, &["reshape"], &[]);
    graph.operations.push(norm);
    for index in 0..32 {
        graph.operations.push(request_op(&format!("rotary-{index}"), Op::RotaryEmbedding, &["norm"], &[1, 1, 2, 3]));
    }
    assert_eq!(compare_requests(&graph).unwrap(), BTreeMap::from([
        ("b".into(), (6, 1, 3)), ("w".into(), (6, 5, 3)),
    ]));
}

#[test]
fn funded_reverse_long_chain() {
    let mut graph = request_fixture();
    let mut predecessor = String::from("linear");
    for index in 0..1024 {
        let id = format!("chain-{index}");
        graph.operations.push(request_op(&id, Op::Reshape, &[&predecessor], &[]));
        predecessor = id;
    }
    graph.operations[3].inputs[0] = predecessor;
    assert_eq!(compare_requests(&graph).unwrap(), BTreeMap::from([
        ("b".into(), (6, 1, 3)), ("w".into(), (6, 5, 3)),
    ]));
}

#[test]
fn funded_reverse_geometry_lookup_preserves_legacy_quirks() {
    let mut graph = request_fixture();
    // Geometry input is a direct lookup, even with unsupported producer kind.
    // Only last shape dimension matters; extra inputs and dtype are ignored.
    graph.operations[0].output_shape = vec![999, 0, 7];
    graph.operations[1].inputs.push("nonexistent-extra".into());
    graph.operations[2].inputs.push("nonexistent-extra".into());
    graph.operations[3].inputs.push("nonexistent-extra".into());
    graph.operations[1].attributes = serde_json::json!({"weight":"w", "bias":17, "dtype":"not-a-dtype"});
    assert_eq!(compare_requests(&graph).unwrap(), BTreeMap::from([("w".into(), (6, 7, 3))]));
    graph.operations.push(request_op("input", Op::AttentionMask, &[], &[1, 11]));
    assert_eq!(compare_requests(&graph).unwrap(), BTreeMap::from([("w".into(), (6, 11, 3))]));
}

#[test]
fn funded_reverse_empty_and_all_shadow_rotaries() {
    assert_eq!(compare_requests(&request_graph(vec![])).unwrap(), BTreeMap::new());
    let mut graph = request_fixture();
    // Both rotaries remain emitters even though the last ID match is nonrotary.
    let mut duplicate = graph.operations[3].clone();
    duplicate.output_shape[3] = 2;
    graph.operations.push(duplicate);
    graph.operations.push(request_op("rotary", Op::Tanh, &[], &[]));
    assert_eq!(compare_requests(&graph), Err(Error::Binding)); // conflicting widths
    graph.operations[4].output_shape[3] = 3;
    assert_eq!(compare_requests(&graph).unwrap(), BTreeMap::from([
        ("b".into(), (6, 1, 3)), ("w".into(), (6, 5, 3)),
    ]));
    graph.operations[3].output_shape.clear();
    assert_eq!(compare_requests(&graph), Err(Error::Shape)); // shadowed first still checked
}

#[test]
fn funded_reverse_weight_and_bias_conflicts() {
    let mut graph = request_fixture();
    graph.operations[1].attributes["bias"] = serde_json::json!("w");
    assert_eq!(compare_requests(&graph), Err(Error::Binding)); // weight inserted before bias
    graph.operations[0].output_shape = vec![1];
    assert_eq!(compare_requests(&graph).unwrap(), BTreeMap::from([("w".into(), (6, 1, 3))]));
}

#[test]
fn funded_reverse_partial_allocation_cleanup() {
    let graph = request_fixture();
    let before = graph.clone();
    let n = graph.operations.len();
    for fail_before in 1..=3 {
        let mut fault = ReserveFault { fail_before, ..ReserveFault::default() };
        assert!(matches!(ScratchBuffers::new(n, Some(&mut fault)), Err(Error::Allocation)));
        assert_eq!(fault.attempts, fail_before);
        let mut expected = [0; 3];
        expected[..fail_before - 1].fill(n);
        // Observation is written ONLY after explicit drop in the common real /
        // injected error branch. No pointer or live owner escapes that branch.
        assert_eq!(fault.retired, Some(expected));
        assert_eq!(graph, before);
    }
    assert_eq!(compare_requests(&graph).unwrap().len(), 2);
}
