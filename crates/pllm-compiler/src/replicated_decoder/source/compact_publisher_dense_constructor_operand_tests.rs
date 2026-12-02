//! Refusal-only operand witness, NOT collection funding or a live-grow pilot.
//! Evaluate all checked legacy arithmetic first. Replace only dense gamma and
//! norm-block operands with geometry bounds. This does not qualify the rest of
//! the reservation or authorize the body. Original controller, visits, reverse
//! work and layouts are unchanged.
use super::*;
use std::cell::RefCell;

#[derive(Clone, Copy)]
pub(in crate::replicated_decoder) struct Observation {
    pub count: usize,
    pub max_id_bytes: usize,
    pub reverse_work: u64,
    pub records: usize,
    pub width: usize,
    pub gamma_bytes: usize,
    pub norm_block_bytes: usize,
    pub candidate_gamma_bytes: usize,
    pub candidate_norm_block_bytes: usize,
    pub norm_tree_bytes: usize,
    pub delta: usize,
    pub installed_manifest: usize,
    pub installed_collection: usize,
    pub installed_initial_collection: usize,
    pub candidate_manifest: usize,
    pub candidate_initial_collection: usize,
    pub visits: u64,
    pub initial_visits: u64,
}

fn rank_one_gamma_bound(operations: &[pllm_models::ModelOperation]) -> Result<usize, String> {
    use pllm_models::ModelOperator;

    let mut gamma_count = 0usize;
    let mut rank_one_width = 0usize;
    for op in operations {
        let gamma = op.operator == ModelOperator::RmsNorm
            && op.attributes.get("weight").and_then(|v| v.as_str()).is_some();
        let bias = op.attributes.get("bias").and_then(|v| v.as_str()).is_some();
        if gamma {
            gamma_count = add(gamma_count, 1)?;
        }
        if gamma || bias {
            let width = op.output_shape.last().copied().ok_or("empty compact source shape")?;
            let width = usize::try_from(width).map_err(|_| "compact width overflow")?;
            rank_one_width = rank_one_width.max(width);
        }
    }
    // Each distinct gamma key comes from an RMS weight, which must insert a
    // rank-one shape. Later weights cannot change it (shape conflicts refuse),
    // but any later bias with that key can replace it with another rank-one
    // shape. Include all bias widths without an extra key registry.
    mul(mul(gamma_count, rank_one_width)?, size_of::<i64>())
}

thread_local! {
    // None: installed operands. false: read-only full comparator. true: witness.
    static ACTIVE: RefCell<Option<(bool, Option<Observation>)>> = const { RefCell::new(None) };
}

pub(in crate::replicated_decoder) struct Scope(std::marker::PhantomData<std::rc::Rc<()>>);
impl Scope {
    pub(in crate::replicated_decoder) fn observation(&self) -> Observation {
        ACTIVE.with_borrow(|slot| slot.as_ref().unwrap().1.expect("ordinary census-to-collect seam"))
    }
}
impl Drop for Scope {
    fn drop(&mut self) { ACTIVE.with_borrow_mut(|slot| *slot = None); }
}

impl Publisher {
    pub(in crate::replicated_decoder) fn arm_dense_constructor_operands_for_test(candidate: bool) -> Scope {
        ACTIVE.with_borrow_mut(|slot| {
            assert!(slot.is_none());
            *slot = Some((candidate, None));
        });
        Scope(std::marker::PhantomData)
    }
}

pub(super) fn operands(
    header: &SourceHeaderEntry, records: usize, width: usize, norm_bytes: usize,
    manifest: usize, collection: usize, initial_collection: usize, visits: u64, initial_visits: u64,
    (count, max_id_bytes): (usize, usize),
) -> Result<(usize, usize), String> {
    ACTIVE.with_borrow_mut(|slot| {
        let Some((candidate, observation)) = slot else { return Ok((manifest, initial_collection)); };
        assert!(observation.is_none(), "one ordinary constructor per witness");
        assert!(header.manifest().tensors.is_empty() && header.manifest().norms.is_empty());
        assert!(crate::replicated_decoder::program::source_entry::ingress::collected_header_probe::step().is_none());
        assert!(!crate::replicated_decoder::program::source_entry::ingress::handoff_tests::real_fixture_matches(
            header.original().budget()), "no mutation-capable collector observer");
        // Deliberately frozen to the 24-layer dense fixture. Not an arbitrary
        // under-reserved constructor API and not a caller-minted certificate.
        assert_eq!((records, width), (291, 151_936));
        // The fixture-only gamma observation below is outside the ledger.
        // A future installed path must collect these scalars in a paid walk.
        assert_eq!(count, 678);
        assert_eq!(header.original().plan().prefill.operations.len(), count);
        let reverse_work = source_norms::funded_reverse_quote(count, max_id_bytes)
            .map_err(compact_norm_error)?.work;
        let gamma_bytes = mul(mul(records, width)?, size_of::<i64>())?;
        let norm_block_bytes = mul(mul(records, width)?, 3 * size_of::<u128>())?;
        let norm_tree_bytes = mul(records,
            source_registry::tree_entry_bytes::<(String, source_norms::BlockNorms)>()
                .map_err(compact_norm_error)?)?;
        assert_eq!(norm_bytes, add(norm_tree_bytes, norm_block_bytes)?);
        let candidate_gamma_bytes = rank_one_gamma_bound(&header.original().plan().prefill.operations)?;
        // requests_envelope bounds the entire retained geometry set by this
        // limit; each completed scan uses that geometry and checks actual
        // block capacity. Keep the existing norm tree and scan scratch terms.
        let candidate_norm_block_bytes = source_norms::MAX_METADATA_BYTES;
        let gamma_delta = gamma_bytes.checked_sub(candidate_gamma_bytes).ok_or("gamma bound exceeds legacy operand")?;
        let norm_delta = norm_block_bytes.checked_sub(candidate_norm_block_bytes).ok_or("norm bound exceeds legacy operand")?;
        let delta = mul(4, add(gamma_delta, norm_delta)?)?;
        let candidate_manifest = manifest.checked_sub(delta).expect("dense manifest terms present");
        let candidate_initial_collection = initial_collection.checked_sub(delta)
            .expect("dense collection terms present");
        assert!(candidate_manifest > 0);
        assert_eq!(candidate_initial_collection.checked_sub(collection.checked_sub(delta).unwrap()),
            initial_collection.checked_sub(collection));
        *observation = Some(Observation {
            count, max_id_bytes, reverse_work,
            records, width, gamma_bytes, norm_block_bytes,
            candidate_gamma_bytes, candidate_norm_block_bytes, norm_tree_bytes, delta,
            installed_manifest: manifest, installed_collection: collection,
            installed_initial_collection: initial_collection,
            candidate_manifest, candidate_initial_collection, visits, initial_visits,
        });
        Ok(if *candidate { (candidate_manifest, candidate_initial_collection) }
            else { (manifest, initial_collection) })
    })
}

pub(super) fn before_body() {
    // This is containment, NOT a forced debit refusal. It runs only if the real
    // capacity + prepay path unexpectedly succeeds, BEFORE any collection body.
    ACTIVE.with_borrow(|slot| {
        assert!(!matches!(slot, Some((true, _))),
            "dense operand witness must never enter under-reserved collection builder");
    });
}

#[test]
fn dense_constructor_operand_scope_and_guard_are_default_off() {
    before_body();
    let scope = Publisher::arm_dense_constructor_operands_for_test(true);
    assert!(std::panic::catch_unwind(before_body).is_err());
    drop(scope);
    before_body();
}

#[test]
fn dense_constructor_geometry_covers_actual_gamma_and_norm_backing() {
    let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
    let plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
    let (shapes, _) = program::source_shapes_from_plan(&plan, WeightMode::Public).unwrap();
    let gamma = gamma_keys_from_operations(&plan.prefill.operations).unwrap();
    let gamma_bytes = gamma.iter().map(|key| {
        let [width] = shapes[key].as_slice() else { panic!("gamma is rank one"); };
        *width * size_of::<i64>()
    }).sum::<usize>();
    assert_eq!(gamma_bytes, 351_232);
    assert_eq!(rank_one_gamma_bound(&plan.prefill.operations), Ok(gamma_bytes));

    let requests = source_norms::requests_funded(&plan.prefill).unwrap();
    let envelope = source_norms::requests_envelope(&requests).unwrap();
    let block_bytes = requests.values().map(|&(rows, columns, block_rows)|
        source_norms::BlockScan::exact_layout(rows, columns, block_rows).unwrap().block_bytes
    ).sum::<usize>();
    assert!(block_bytes > 0 && block_bytes <= envelope.retained_bytes);
    assert!(envelope.total_bytes <= source_norms::MAX_METADATA_BYTES);
}

#[test]
fn dense_constructor_gamma_bound_includes_later_wider_bias_alias() {
    use pllm_models::ModelOperator;

    let config = include_bytes!("../../../../../tests/fixtures/qwen25_0_5b_config.json");
    let mut plan = program::lower_with_weights(config, 4, 2, WeightMode::Public).unwrap();
    let operations = &mut plan.prefill.operations;
    let gamma_key = operations.iter().find(|op| op.operator == ModelOperator::RmsNorm)
        .unwrap().attributes["weight"].as_str().unwrap().to_owned();
    let mut alias = operations.last().unwrap().clone();
    alias.attributes = serde_json::json!({ "bias": gamma_key.as_str() });
    *alias.output_shape.last_mut().unwrap() = 2_048;
    operations.push(alias);
    assert_eq!(rank_one_gamma_bound(operations), Ok(49 * 2_048 * 8));

    let (shapes, _) = program::source_shapes_from_plan(&plan, WeightMode::Public).unwrap();
    assert_eq!(shapes[&gamma_key], [2_048]);
}

#[test]
fn dense_constructor_operands_preserve_legacy_census_builder_and_guard_order() {
    let source = include_str!("compact_publisher.rs");
    let census = source.split_once("macro_rules! compact_constructor_census {").unwrap().1
        .split_once("macro_rules! compact_disk_tail {").unwrap().0;
    for unchanged in [
        "let gamma_bytes = $mul($mul($records, $width)?, size_of::<i64>())?;",
        "let norm_tree = source_registry::tree_entry_bytes::<(String, source_norms::BlockNorms)>().map_err($map)?;",
        "let $norm_bytes = $mul($records, $add(norm_tree, $mul($width, 3 * size_of::<u128>())?)?)?;",
        "let $initial_collection_bytes = $add($collection_bytes, reverse.peak_bytes)?;",
        "let $initial_visits = $visits.checked_add(reverse.work).ok_or($initial_error)?;",
    ] {
        assert!(census.contains(unchanged), "{unchanged}");
    }
    let ordinary = source.split_once("fn construct(").unwrap().1
        .split_once("pub(super) fn retained(").unwrap().0;
    let mut cursor = 0;
    for site in [
        "compact_constructor_census!(",
        "dense_constructor_operand_tests::operands(",
        ".collect(",
        "}, initial_visits, |original, _| {",
        "#[cfg(test)]\n                dense_constructor_operand_tests::before_body();",
        "compact_build_body!(original,directory,root,norm_scan,norm_bytes,names)",
    ] {
        cursor += ordinary[cursor..].find(site).expect(site) + site.len();
    }
    let build = source.split_once("macro_rules! compact_build_body {").unwrap().1
        .split_once("fn seeded_build_factory(").unwrap().0;
    assert!(!build.contains("dense_constructor_operand_tests"));
    assert!(build.contains("program::source_shapes_from_plan($original.plan(), WeightMode::Public)"));
    assert!(build.contains("if envelope.total_bytes"));
    assert!(build.contains("add($norm_bytes, $names).map_err(allocation)?"));
    assert!(build.contains("ordered.try_reserve_exact(shapes.len()).map_err(allocation)?;"));
    assert!(ordinary.contains("manifest_bytes,\n            collection_bytes,\n            visits,"));
}
