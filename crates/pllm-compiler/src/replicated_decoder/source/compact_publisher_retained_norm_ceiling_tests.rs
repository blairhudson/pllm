use super::{
    bounded_add as add, seeded_mul as mul, size_of, source_norms, source_registry, Collection,
    CompactPublisher, Error, Manifest, Publisher, SourceTensor,
};

fn retained_ceiling() -> Result<(usize, usize), Error> {
    let block = source_norms::retained_block_size();
    let slots = source_norms::MAX_METADATA_BYTES / mul(4, block)?;
    Ok((slots, mul(slots, block)?))
}

// Shadow the census's two checked parent expressions in their original order.
// Names, file bytes, header capacities and scratch are fixture inputs, not a
// full publisher quote. Only the retained block backing changes between sides.
fn compare(
    records: usize,
    width: usize,
    scratch: usize,
) -> Result<(usize, usize, [usize; 2], [usize; 2]), Error> {
    let names = 17;
    let files = 128;
    let tree = source_registry::tree_entry_bytes::<(String, SourceTensor)>()?;
    let norm_tree = source_registry::tree_entry_bytes::<(String, source_norms::BlockNorms)>()?;
    let shape = mul(records, add(tree, 2 * size_of::<usize>())?)?;
    let gamma = mul(mul(records, width)?, size_of::<i64>())?;
    let per_record = mul(width, 3 * size_of::<u128>())?;
    let old = mul(records, add(norm_tree, per_record)?)?;

    let manifest = |norm| {
        add(
            add(size_of::<Manifest>(), add(7, 11)?)?,
            mul(4, add(add(shape, gamma)?, add(norm, names)?)?)?,
        )
    };
    let old_manifest = manifest(old)?;
    let scan = source_norms::BlockScan::storage_hull_bytes(width)?;
    let collection = |norm| {
        add(
            mul(4, names)?,
            add(
                mul(
                    3,
                    size_of::<Publisher>()
                        + size_of::<CompactPublisher>()
                        + size_of::<Collection>(),
                )?,
                add(
                    scratch,
                    mul(
                        4,
                        add(
                            add(shape, names)?,
                            add(gamma, add(add(files, scan)?, norm)?)?,
                        )?,
                    )?,
                )?,
            )?,
        )
    };
    let old_collection = collection(old)?;

    // Do not let the cap rescue an overflow in either original parent.
    let dense = mul(records, per_record)?;
    let (_, ceiling) = retained_ceiling()?;
    let capped = add(mul(records, norm_tree)?, dense.min(ceiling))?;
    Ok((
        old,
        capped,
        [old_manifest, old_collection],
        [manifest(capped)?, collection(capped)?],
    ))
}

fn assert_savings(records: usize, width: usize, dense: usize, delta: usize) {
    let (old, capped, old_parents, capped_parents) = compare(records, width, 37).unwrap();
    let tree = records
        * source_registry::tree_entry_bytes::<(String, source_norms::BlockNorms)>().unwrap();
    assert_eq!(old, tree + dense);
    assert_eq!(capped, tree + dense - delta);
    let drops: [u128; 2] = std::array::from_fn(|i| (old_parents[i] - capped_parents[i]) as u128);
    assert_eq!(drops, [4 * delta as u128; 2]);
    // Sum differences, not full allowances: each original parent only needs
    // to be representable on its own.
    assert_eq!(drops.into_iter().sum::<u128>(), 8 * delta as u128);
}

#[test]
fn retained_norm_ceiling_does_not_discount_zero_or_tiny_census() {
    assert_savings(0, 1, 0, 0);
    assert_savings(1, 1, 48, 0);
}

#[test]
fn retained_norm_ceiling_preserves_original_checked_failures() {
    // Zero records do not bypass the inner width multiplication.
    assert_eq!(compare(0, usize::MAX / 48 + 1, 37), Err(Error::Bounds));
    // Original norm bytes fit; the manifest parent's 4x term does not.
    assert_eq!(compare(1, usize::MAX / 96, 37), Err(Error::Bounds));
    // Manifest fits. Adding scratch would bring the original collection
    // allowance to MAX + 1, even though its discounted counterpart would fit.
    let width = retained_ceiling().unwrap().0 + 1;
    let (_, _, [_, old], [_, capped]) = compare(1, width, 0).unwrap();
    assert!(old > capped);
    let last_scratch = usize::MAX - old;
    assert_eq!(compare(1, width, last_scratch).unwrap().2[1], usize::MAX);
    assert_eq!(compare(1, width, last_scratch + 1), Err(Error::Bounds));
}

#[cfg(target_arch = "aarch64")]
#[test]
fn retained_norm_ceiling_pins_scalar_boundary_and_large_census() {
    assert_eq!(source_norms::retained_block_size(), 48);
    assert_eq!(retained_ceiling(), Ok((5_461, 262_128)));
    assert_savings(1, 5_461, 262_128, 0);
    assert_savings(1, 5_462, 262_176, 48);
    assert_savings(291, 151_936, 2_122_242_048, 2_121_979_920);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn retained_norm_ceiling_is_not_aggregate_request_fit() {
    use std::collections::BTreeMap;

    let shape = (1_820, 1, 1);
    let mut requests = BTreeMap::from([("a".into(), shape), ("b".into(), shape)]);
    let prefix = source_norms::requests_envelope(&requests).unwrap();
    assert!(prefix.total_bytes > 0);
    requests.insert("c".into(), shape);
    // All 5,460 block slots fit the scalar ceiling, but the real envelope
    // also charges headers, trees, keys and scan/output overlap. This is a
    // synthetic preflight check, not an observed publisher-route refusal.
    assert!(requests.len() * shape.0 <= retained_ceiling().unwrap().0);
    assert_eq!(
        source_norms::requests_envelope(&requests),
        Err(Error::Bounds)
    );
}
