use super::*;
use crate::replicated_decoder::{sdk::SourceRequestImport, Publisher};

#[test]
fn source_union_quote_matches_typed_manifest_and_adds_to_bootstrap() {
    use std::alloc::{Layout, LayoutError};
    use std::array::IntoIter;
    use std::sync::atomic::{AtomicUsize, Ordering};

    type Z = usize;
    type D = pllm_garble::shared_allocation::Error;
    type X = pllm_core::puma::Error;
    type B = pllm_garble::shared_allocation::Budget;
    type O = pllm_garble::shared_allocation::OwnedBudget;
    type R = pllm_garble::shared_allocation::OwnedBudgetResources;
    type G = pllm_garble::shared_allocation::OwnedExternalCharge;
    type I = SourceRequestImport;
    type V = &'static [u8];
    type H = Option<G>;
    type SV = Option<(V, V)>;

    // Literal recipe (24), independent of production K*/FIXED constants.
    // Arithmetic/API composition only: not census exhaustiveness, actual
    // compiler call binding, physical storage, work or full-resource funding.
    let fixed = [
        // Kctor.
        (13, size_of::<Z>()),
        (4, size_of::<bool>()),
        (2, size_of::<D>()),
        (2, size_of::<AtomicUsize>()),
        (4, size_of::<B>()),
        (3, size_of::<Result<B, D>>()),
        (6, size_of::<Result<O, D>>()),
        (2, size_of::<R>()),
        (1, size_of::<Result<R, D>>()),
        (4, size_of::<&B>()),
        (4, size_of::<Result<(), D>>()),
        (3, size_of::<()>()),
        (1, size_of::<Arc<B>>()),
        (1, size_of::<O>()),
        // Kused.
        (1, size_of::<&B>()),
        (1, size_of::<&AtomicUsize>()),
        (1, size_of::<Ordering>()),
        (2, size_of::<Z>()),
        // Kresources: 61 occurrences, including the actual (Layout, Z) order.
        (26, size_of::<Z>()),
        (3, size_of::<Layout>()),
        (3, size_of::<&Layout>()),
        (1, size_of::<(Layout, Z)>()),
        (1, size_of::<Result<(Layout, Z), LayoutError>>()),
        (1, size_of::<Result<(Layout, Z), D>>()),
        (1, size_of::<LayoutError>()),
        (1, size_of::<[Z; 7]>()),
        (1, size_of::<IntoIter<Z, 7>>()),
        (1, size_of::<&mut IntoIter<Z, 7>>()),
        (3, size_of::<Option<Z>>()),
        (3, size_of::<Result<Z, D>>()),
        (9, size_of::<D>()),
        (1, size_of::<R>()),
        (6, size_of::<Result<R, D>>()),
        // Four Kreserve_fixed instances; no guessed closure capture width.
        (4 * 19, size_of::<Z>()),
        (4, size_of::<&B>()),
        (4 * 2, size_of::<&AtomicUsize>()),
        (4 * 3, size_of::<Ordering>()),
        (4 * 5, size_of::<Option<Z>>()),
        (4, size_of::<bool>()),
        (4, size_of::<Result<Z, Z>>()),
        (4, size_of::<Result<Z, D>>()),
        (4 * 3, size_of::<D>()),
        (4 * 2, size_of::<Result<(), D>>()),
        (4, size_of::<()>()),
        // Two Kcharge instances.
        (2 * 7, size_of::<Z>()),
        (2, size_of::<&O>()),
        (2, size_of::<&B>()),
        (2, size_of::<&Arc<B>>()),
        (2, size_of::<Option<Z>>()),
        (2, size_of::<Result<Z, D>>()),
        (2 * 3, size_of::<D>()),
        (2, size_of::<Result<(), D>>()),
        (2, size_of::<()>()),
        (2, size_of::<Arc<B>>()),
        (2, size_of::<G>()),
        (2 * 4, size_of::<Result<G, D>>()),
        // Kcaller.
        (56, size_of::<Z>()),
        (1, size_of::<i32>()),
        (3, size_of::<bool>()),
        (3, size_of::<V>()),
        (1, size_of::<SV>()),
        (2, size_of::<&O>()),
        (2, size_of::<O>()),
        (3, size_of::<G>()),
        (4, size_of::<H>()),
        (1, size_of::<Result<O, D>>()),
        (1, size_of::<Result<O, X>>()),
        (2, size_of::<Result<G, D>>()),
        (2, size_of::<Result<G, X>>()),
        (5, size_of::<Result<I, X>>()),
        (10, size_of::<X>()),
        (3, size_of::<D>()),
        // DELTAcaller.
        (3, size_of::<Z>()),
        (1, size_of::<&O>()),
        (1, size_of::<()>()),
        (1, size_of::<Result<Z, D>>()),
        (1, size_of::<Result<Z, X>>()),
        (1, size_of::<Result<(), D>>()),
        (1, size_of::<Result<(), X>>()),
        (2, size_of::<Result<I, X>>()),
        (6, size_of::<X>()),
        (2, size_of::<D>()),
        // KAPI.
        (2, size_of::<Z>()),
        (1, size_of::<&O>()),
        (1, size_of::<&B>()),
        (2, size_of::<Result<(), D>>()),
        // Hfixed: 31Z/8Option includes the closure_bytes/reference_bytes
        // checked_add operand reads; these are SOURCE values, not padding.
        (31, size_of::<Z>()),
        (6, size_of::<(Z, Z)>()),
        (8, size_of::<Option<Z>>()),
        (10, size_of::<Result<Z, D>>()),
        (4, size_of::<D>()),
    ]
    .into_iter()
    .try_fold(0usize, |sum, (count, width)| {
        width.checked_mul(count).and_then(|term| sum.checked_add(term))
    })
    .unwrap();
    // Measure the actual opaque closure/reference through the public layout
    // API; do not assume two usize captures or invoke the update callback.
    let widths = R::reserve_update_layout();
    let expected = fixed
        .checked_add(16usize.checked_mul(widths.0).unwrap())
        .unwrap()
        .checked_add(2usize.checked_mul(widths.1).unwrap())
        .unwrap();
    let extra = source_union_quote().unwrap();
    assert_eq!(extra, expected);

    let resources = O::resources().unwrap();
    let baseline = resources.initial_reserved_bytes;
    let root = O::new(MAX_ALLOCATION_BYTES).unwrap();
    let identity = root.budget() as *const B;
    assert_eq!(root.budget().used_bytes(), baseline);
    root.reserve_bootstrap(extra).unwrap();
    let retained = baseline.checked_add(expected).unwrap();
    assert_eq!(root.budget().used_bytes(), retained);
    assert_eq!(root.budget().admitted_peak_bytes(), retained);
    let clone = root.try_clone().unwrap();
    assert_eq!(clone.budget() as *const B, identity);
    assert_eq!(clone.budget().used_bytes(), retained + size_of::<O>());
    drop(clone);
    assert_eq!(root.budget() as *const B, identity);
    assert_eq!(root.budget().used_bytes(), retained);
    assert_eq!(O::resources().unwrap(), resources);
    // No triggerable fixed-width production quote overflow is supplied here;
    // its refusal branches and pre-JSON call order remain SOURCE-only proof.
}

#[test]
fn source_prefix_length_refusals() {
    // Actual entry guards: no fixture, model construction or native execution.
    // These results alone do not prove that JSON was never reached; ordering
    // is a separate SOURCE inspection, not a factory-trap assertion.
    let oversized = vec![b'x'; (1 << 20) + 1];
    for raw in [&b""[..], oversized.as_slice()] {
        assert!(matches!(SourceRequestImport::new(raw), Err(Error::Bounds)));
        assert!(matches!(
            SourceRequestImport::new_checked_public(raw, b"x", b"x"),
            Err(Error::Bounds)
        ));
    }
    let experiment = &oversized[..(32 << 10) + 1];
    let config = &oversized[..super::source_policy::CONFIG_BYTES + 1];
    for (experiment, config) in [
        (&b""[..], &b"x"[..]),
        (experiment, &b"x"[..]),
        (&b"x"[..], &b""[..]),
        (&b"x"[..], config),
    ] {
        assert!(matches!(
            SourceRequestImport::new_checked_public(b"x", experiment, config),
            Err(Error::Bounds)
        ));
        assert!(matches!(
            SourceRequestImport::quote_checked_public(experiment, config, 1, 1),
            Err(Error::Bounds)
        ));
    }
}

type Fixture = (Publisher, Vec<u8>, Vec<(String, Vec<u8>)>);

// Real original-source/config/import reservations in both existing concrete
// directory representations. Rebuilding the importer below is test arrangement,
// not a new production route, mock grant or escaped config/source authority.
pub(super) fn backing_candidate_pending(wrapped: bool, complete: bool) -> Pending {
    backing_candidate_pending_with_storage(wrapped, complete, "compact")
}

fn backing_candidate_pending_with_storage(wrapped: bool, complete: bool, storage: &str) -> Pending {
    let (_, raw, data) = fixture();
    let manifest: Manifest = serde_json::from_slice(&raw).unwrap();
    let mut experiment = serde_json::json!({
        "schema": "pllm.experiment.v1", "name": "source-backing-candidate",
        "pipeline": {"model": {"source": "original-tiny-source"}, "components": {
            "linear": {"component": crate::replicated_decoder::sdk::PROTOCOL,
                "params": {"weights": "public", "range_policy": "checked",
                    "max_abs_activation": 1, "storage": storage}}}},
        "deployment": {"kind": "local", "root": "."},
        "budget": {"requests": 1, "max_input_tokens": 4, "max_new_tokens": 2}
    });
    match storage {
        "compact" => {}, // Preserve the existing compact JSON without mutation.
        "expanded" => {
            // SDK source contract selects expanded storage by omission only.
            experiment["pipeline"]["components"]["linear"]["params"]
                .as_object_mut().unwrap().remove("storage");
        }
        _ => panic!("unsupported fixture storage: {storage}"),
    }
    let experiment = serde_json::to_vec(&experiment).unwrap();
    let mut entry = SourceRequestImport::new_checked_public_directory_candidate(
        &raw, &experiment, &manifest.config, wrapped,
    ).unwrap();
    if complete {
        for (key, bytes) in &data { entry.append(key, 0, bytes).unwrap(); }
    }
    entry.0.take().unwrap()
}

fn norm_candidate_ingress(wrapped: bool) -> SourceRequestImport {
    norm_candidate_ingress_with_storage(wrapped, "compact")
}

fn norm_candidate_ingress_with_storage(wrapped: bool, storage: &str) -> SourceRequestImport {
    let Pending { directory, importer, original, manifest, raw, limits, storage,
        registry, imports, controller, root } = backing_candidate_pending_with_storage(wrapped, false, storage);
    // Discard the old Legacy importer, then reconstruct through the genuine
    // owned-ingress transition and fresh admission/debits. Never relabel or
    // retrofit its Pending/clone as checked; consumers reject that old form.
    drop(importer);
    drop((registry, imports));
    ingress::OwnedSourceIngress { directory, original, raw, limits, storage, controller, root }
        .into_pending_candidate(manifest).unwrap()
}

#[test]
fn directory_candidate_fixed_parent_path_proof_is_derived() {
    let (name, parent, first, second, path, overlap) =
        snapshot_directory::OwnedSnapshotDirectory::candidate_path_bounds_for_tests().unwrap();
    assert_eq!(parent, snapshot_directory::parent().unwrap().as_os_str().len());
    assert_eq!(name, "pllm-source-".len() + 12);
    assert_eq!(path, parent + 1 + name);
    assert_eq!(first, (2 * parent).max(parent + 1).max(8));
    assert_eq!(second, (2 * first).max(path).max(8));
    assert_eq!(overlap, name + parent + first + second + 2 * path);
    #[cfg(target_os = "macos")]
    assert_eq!((parent, name, path, first, second), (12, 24, 37, 24, 48));
    assert!(pllm_models::source_work::source_backing_tail_quote(
        pllm_models::source_work::SourceBackingBounds { q_pub: 1, q_dir: usize::MAX },
    ).is_err());
}

#[test]
fn directory_candidate_exact_one_short_and_foreign_precede_factory() {
    for wrapped in [false, true] {
        let Pending { directory, importer, original, manifest, raw, limits, storage: _,
            registry, imports, controller, root } = backing_candidate_pending(wrapped, false);
        drop(importer);
        if wrapped { directory.as_ref().unwrap().retire().unwrap(); }
        drop(directory);
        let Pending { directory: foreign_directory, importer: foreign_importer,
            original: foreign_original, manifest: foreign_manifest, raw: foreign_raw,
            limits: foreign_limits, storage: _, registry: foreign_registry,
            imports: foreign_imports, controller: foreign_controller, root: foreign_root,
        } = backing_candidate_pending(wrapped, false);
        drop(foreign_importer);
        if wrapped { foreign_directory.as_ref().unwrap().retire().unwrap(); }
        drop(foreign_directory);
        let factories = snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
        let used_work = backing_source_used(&original, limits);
        let foreign_work = backing_source_used(&foreign_original, foreign_limits);
        let observations = snapshot_directory::OwnedSnapshotDirectory::debit_observations_for_tests();
        // Real foreign source/controller/root, exercising BOTH candidate routes:
        // first foreign controller, then foreign original/root identity.
        for payer_root in [&root, &foreign_root] {
            let refused = if wrapped {
                snapshot_directory::OwnedSnapshotDirectory::prepare_candidate(&original, &foreign_controller, payer_root)
            } else {
                snapshot_directory::OwnedSnapshotDirectory::create_candidate(&original, &foreign_controller, payer_root)
            };
            assert!(matches!(refused, Err(Error::Binding)));
        }
        assert_eq!(backing_source_used(&original, limits), used_work);
        assert_eq!(backing_source_used(&foreign_original, foreign_limits), foreign_work);
        assert_eq!(snapshot_directory::OwnedSnapshotDirectory::debit_observations_for_tests(), observations);
        assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(), factories);
        let need = snapshot_directory::OwnedSnapshotDirectory::candidate_additional_bytes_for_tests(wrapped).unwrap();
        let mut outside = root.charge_external(0).unwrap();
        let exact = MAX_PROGRAM_BYTES - root.budget().used_bytes() - need;
        outside.resize_payload(exact + 1).unwrap();
        let used = root.budget().used_bytes();
        let refused = if wrapped {
            snapshot_directory::OwnedSnapshotDirectory::prepare_candidate(&original, &controller, &root)
        } else {
            snapshot_directory::OwnedSnapshotDirectory::create_candidate(&original, &controller, &root)
        };
        assert!(matches!(refused, Err(Error::Bounds)));
        assert_eq!(root.budget().used_bytes(), used);
        assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(), factories);
        outside.resize_payload(exact).unwrap();
        let directory = if wrapped {
            snapshot_directory::OwnedSnapshotDirectory::prepare_candidate(&original, &controller, &root).unwrap()
        } else {
            snapshot_directory::OwnedSnapshotDirectory::create_candidate(&original, &controller, &root).unwrap()
        };
        assert!(directory.directory_tail_for_tests().is_some());
        assert_eq!(root.budget().used_bytes(), MAX_PROGRAM_BYTES);
        drop(outside);
        if wrapped { directory.start().unwrap(); directory.retire().unwrap(); }
        drop(directory);
        // Original caller reservation remains resident after child teardown and
        // after the helper's successful return, not merely during construction.
        assert!(controller.is_for(root.budget()));
        assert!(controller.payload_bytes() >= snapshot_directory::DIRECTORY_ENTRY_BYTES);
        assert!(root.budget().used_bytes() >= controller.charged_bytes());
        drop((original, manifest, raw, registry, imports, controller, root,
            foreign_original, foreign_manifest, foreign_raw, foreign_registry,
            foreign_imports, foreign_controller, foreign_root));
    }
}

#[test]
fn directory_candidate_work_exact_one_short_and_entry_tail_ordering() {
    use snapshot_directory::OwnedSnapshotDirectory as Directory;
    let entry_work = snapshot_directory::DIRECTORY_ENTRY_WORK;
    for wrapped in [false, true] {
        // Fresh genuine Original ledger for every refusal: refused admission
        // burns siblings. No reset, mocked payer, new ceiling or refund.
        for boundary in 0..6 {
            let Pending { directory, importer, original, manifest, raw, limits, storage: _,
                registry, imports, controller, root } = backing_candidate_pending(wrapped, false);
            let tail_work = directory.as_ref().unwrap().directory_tail_for_tests().unwrap();
            drop(importer);
            if wrapped { directory.as_ref().unwrap().retire().unwrap(); }
            drop(directory);
            let entry_and_tail = entry_work.checked_add(tail_work).unwrap();
            // The existing factory helper's 64-work debit is separate from
            // ENTRY and directory tail, and still precedes any factory.
            let complete = entry_and_tail.checked_add(64).unwrap();
            let (remaining, attempts, success) = [
                (entry_work.checked_sub(1).unwrap(), [1, 0, 0], false),
                (entry_work, [1, 1, 0], false),
                (entry_and_tail.checked_sub(1).unwrap(), [1, 1, 0], false),
                (entry_and_tail, [1, 1, 1], false),
                (complete.checked_sub(1).unwrap(), [1, 1, 1], false),
                (complete, [1, 1, 1], true),
            ][boundary];
            let used_work = backing_source_used(&original, limits);
            let debit = limits.max_work.checked_sub(used_work).unwrap().checked_sub(remaining).unwrap();
            original.prepay_compiler_metadata(&controller, debit).unwrap();
            assert_eq!(backing_source_used(&original, limits), limits.max_work - remaining);
            let used_bytes = root.budget().used_bytes();
            let caller_bytes = controller.charged_bytes();
            let factories = Directory::factories_for_tests();
            let before = Directory::debit_observations_for_tests();
            let result = if wrapped {
                Directory::prepare_candidate(&original, &controller, &root)
            } else {
                Directory::create_candidate(&original, &controller, &root)
            };
            let after = Directory::debit_observations_for_tests();
            for phase in 0..3 {
                assert_eq!(after[phase].0 - before[phase].0, attempts[phase],
                    "route={wrapped}, boundary={boundary}, phase={phase}");
                if attempts[phase] != 0 {
                    assert_eq!(after[phase].1, [entry_work, tail_work, 64][phase]);
                    assert!(after[phase].2 >= used_bytes);
                    assert_eq!(after[phase].3, caller_bytes);
                    assert!(after[phase].4, "actual caller/root identity during debit");
                }
            }
            if success {
                let directory = result.unwrap();
                assert_eq!(directory.directory_tail_for_tests(), Some(tail_work));
                // Exactly exhausted but NOT burned: zero debit succeeds, the
                // real existing bootstrap query finds zero remaining work.
                original.prepay_compiler_metadata(&controller, 0).unwrap();
                assert!(matches!(original.lower_bootstrap_bytes(limits), Err(original_source::Error::Work)));
                if wrapped {
                    assert_eq!(Directory::factories_for_tests(), factories);
                    directory.start().unwrap();
                    directory.retire().unwrap();
                }
                assert_eq!(Directory::factories_for_tests(), factories + 1);
                drop(directory);
                original.prepay_compiler_metadata(&controller, 0).unwrap();
                assert!(matches!(original.prepay_compiler_metadata(&controller, 1),
                    Err(original_source::Error::Work)), "exact real ledger boundary, no spare work");
                assert!(matches!(original.lower_bootstrap_bytes(limits), Err(original_source::Error::Burned)));
            } else {
                assert!(matches!(result, Err(Error::Bounds)));
                assert_eq!(Directory::factories_for_tests(), factories);
                assert!(matches!(original.lower_bootstrap_bytes(limits), Err(original_source::Error::Burned)));
            }
            assert_eq!(root.budget().used_bytes(), used_bytes);
            assert!(controller.is_for(root.budget()));
            assert_eq!(controller.charged_bytes(), caller_bytes);
            assert!(controller.payload_bytes() >= snapshot_directory::DIRECTORY_ENTRY_BYTES);
            assert!(used_bytes >= caller_bytes);
            drop((original, manifest, raw, registry, imports, controller, root));
        }
    }
}

#[test]
fn directory_candidate_fallback_faults_retire_token_and_child_not_caller() {
    use snapshot_directory::{set_compact_fault, CompactFault};
    struct Reset;
    impl Drop for Reset { fn drop(&mut self) { set_compact_fault(None); } }
    let _reset = Reset;
    let Pending { directory, importer, original, manifest, raw, limits: _, storage: _,
        registry, imports, controller, root } = backing_candidate_pending(false, false);
    drop((importer, directory));
    for fault in [CompactFault::DirectoryFactory, CompactFault::AnchorFactory, CompactFault::MetadataRefusal] {
        let before = root.budget().used_bytes();
        let need = snapshot_directory::OwnedSnapshotDirectory::candidate_additional_bytes_for_tests(false).unwrap();
        let counter = root.try_clone().unwrap();
        let covered = counter.budget().used_bytes() + need;
        snapshot_directory::OwnedSnapshotDirectory::observe_directory_tail_for_tests(move || {
            assert!(snapshot_directory::OwnedSnapshotDirectory::factory_path_retired_for_tests());
            assert_eq!(counter.budget().used_bytes(), covered,
                "partial handles must retire before tail, tail before actual child cover");
        });
        let tails = snapshot_directory::OwnedSnapshotDirectory::directory_tail_drops_for_tests();
        set_compact_fault(Some(fault));
        assert!(matches!(snapshot_directory::OwnedSnapshotDirectory::create_candidate(
            &original, &controller, &root), Err(Error::Binding)));
        set_compact_fault(None);
        assert_eq!(snapshot_directory::OwnedSnapshotDirectory::directory_tail_drops_for_tests(), tails + 1);
        assert_eq!(root.budget().used_bytes(), before);
        assert!(controller.is_for(root.budget()));
    }
    let before = root.budget().used_bytes();
    let need = snapshot_directory::OwnedSnapshotDirectory::candidate_additional_bytes_for_tests(false).unwrap();
    let counter = root.try_clone().unwrap();
    let covered = counter.budget().used_bytes() + need;
    snapshot_directory::OwnedSnapshotDirectory::observe_directory_tail_for_tests(move || {
        assert!(snapshot_directory::OwnedSnapshotDirectory::factory_path_retired_for_tests());
        assert_eq!(counter.budget().used_bytes(), covered);
    });
    set_compact_fault(Some(CompactFault::PartialUnwind));
    let unwind = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = snapshot_directory::OwnedSnapshotDirectory::create_candidate(&original, &controller, &root);
    }));
    set_compact_fault(None);
    assert!(unwind.is_err());
    assert_eq!(root.budget().used_bytes(), before);
    drop((original, manifest, raw, registry, imports, controller, root));
}

#[test]
fn directory_candidate_raw_unknown_and_remove_failure_retain_exact_tail_and_charge() {
    use snapshot_directory::{set_compact_fault, CompactFault};
    struct Reset;
    impl Drop for Reset { fn drop(&mut self) { set_compact_fault(None); } }
    let _reset = Reset;
    for fault in [CompactFault::Opaque, CompactFault::Remove] {
        let Pending { directory, importer, original, manifest, raw, limits: _, storage: _,
            registry, imports, controller, root } = backing_candidate_pending(true, false);
        drop(importer);
        let directory = if fault == CompactFault::Opaque {
            directory.as_ref().unwrap().retire().unwrap();
            drop(directory);
            let directory = snapshot_directory::OwnedSnapshotDirectory::prepare_candidate(&original, &controller, &root).unwrap();
            set_compact_fault(Some(fault));
            assert!(matches!(directory.start(), Err(Error::Binding)));
            directory
        } else { directory.unwrap() };
        let token = directory.directory_tail_for_tests().unwrap();
        let charge = root.budget().used_bytes();
        let tails = snapshot_directory::OwnedSnapshotDirectory::directory_tail_drops_for_tests();
        set_compact_fault(Some(fault));
        assert!(matches!(directory.retire(), Err(Error::Binding)));
        let retained = directory.pending_state_for_tests();
        assert_eq!(retained, if fault == CompactFault::Opaque {
            (false, false, true, true)
        } else { (true, true, true, false) });
        assert_eq!(directory.directory_tail_for_tests(), Some(token));
        assert_eq!(root.budget().used_bytes(), charge);
        set_compact_fault(None);
        assert!(matches!(directory.retire(), Err(Error::Retired)));
        assert_eq!(directory.pending_state_for_tests(), retained);
        assert_eq!(directory.directory_tail_for_tests(), Some(token));
        drop(directory);
        assert_eq!(snapshot_directory::OwnedSnapshotDirectory::directory_tail_drops_for_tests(), tails);
        assert_eq!(root.budget().used_bytes(), charge);
        // Intentional existing Raw self-retention. No test cycle break, retry,
        // migration to fallback or fabricated cleanup certificate.
        drop((original, manifest, raw, registry, imports, controller, root));
    }
}

#[test]
fn directory_candidate_final_alias_retires_tail_once_not_at_successful_prepare_or_retire() {
    for wrapped in [false, true] {
        let Pending { directory, importer, original, manifest, raw, limits: _, storage: _,
            registry, imports, controller, root } = backing_candidate_pending(wrapped, false);
        drop(importer);
        let directory = directory.unwrap();
        let prepaid = directory.directory_tail_for_tests().unwrap();
        let alias = Arc::clone(&directory);
        let tails = snapshot_directory::OwnedSnapshotDirectory::directory_tail_drops_for_tests();
        if wrapped { directory.retire().unwrap(); }
        assert_eq!(directory.directory_tail_for_tests(), Some(prepaid));
        drop(directory);
        assert_eq!(snapshot_directory::OwnedSnapshotDirectory::directory_tail_drops_for_tests(), tails);
        let before = root.budget().used_bytes();
        drop(alias);
        assert_eq!(snapshot_directory::OwnedSnapshotDirectory::directory_tail_drops_for_tests(), tails + 1);
        assert!(root.budget().used_bytes() < before);
        assert!(root.budget().used_bytes() >= controller.charged_bytes());
        drop((original, manifest, raw, registry, imports, controller, root));
    }
}

#[test]
fn directory_candidate_rejects_unsponsored_prepared_owner_without_retrofit() {
    let Pending { directory, importer, original, manifest, raw, limits, storage,
        registry, imports, controller, root } = backing_candidate_pending(false, false);
    drop((importer, directory, registry, imports));
    let directory = snapshot_directory::OwnedSnapshotDirectory::prepare(&original, &controller, &root).unwrap();
    let observe = Arc::clone(&directory);
    let factories = snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
    assert!(matches!(ingress::OwnedSourceIngress { directory: Some(directory), original,
        raw, limits, storage, controller, root }.into_pending_candidate(manifest), Err(Error::Binding)));
    assert!(observe.directory_tail_for_tests().is_none());
    assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(), factories);
    // Refusal may drop the genuine ingress, but cannot acquire a filesystem or
    // sponsor the escaped ordinary directory after the fact.
    drop(observe);
}

#[test]
fn directory_candidate_fallback_admits_actual_controller_and_expanded_stays_none() {
    for storage_name in ["compact", "expanded"] {
        let Pending { directory, importer, original, manifest, raw, limits, storage,
            registry, imports, controller, root } = backing_candidate_pending_with_storage(false, false, storage_name);
        drop((importer, directory, registry, imports));
        let controller_bytes = controller.payload_bytes();
        let budget = root.budget() as *const _;
        let factories = snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
        let mut entry = ingress::OwnedSourceIngress { directory: None, original, raw,
            limits, storage, controller, root }.into_pending_candidate(manifest).unwrap();
        let pending = entry.0.take().unwrap();
        assert_eq!(pending.root.budget() as *const _, budget);
        assert!(pending.controller.is_for(pending.root.budget()));
        if storage_name == "compact" {
            assert!(pending.directory.as_ref().unwrap().directory_tail_for_tests().is_some());
            assert_eq!(pending.controller.payload_bytes(), controller_bytes + snapshot_directory::DIRECTORY_ENTRY_BYTES);
            assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(), factories + 1);
        } else {
            assert!(pending.directory.is_none());
            assert_eq!(pending.controller.payload_bytes(), controller_bytes);
            assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(), factories);
        }
        drop(pending);
    }
}

// Borrow the genuine parent and child guards before moving the outer owner.
// Owner addresses may change on a move; budget identity/bytes must not. Within
// each destination's before/after pair even the guard address stays unchanged.
fn key_parent_baseline(entry: &SourceRequestImport) -> TestParentHold {
    reset_parent_holds_for_tests();
    let owner = entry.0.as_ref().unwrap();
    observe_child_entry_for_tests(TestHoldPhase::Baseline, Some(&owner.importer), owner.root.budget());
    observe_parent_hold_for_tests(TestHoldPhase::Baseline, &owner.imports, &owner.root, false)
}

fn assert_key_parent_hold(record: TestParentHold, baseline: TestParentHold) {
    assert!(baseline.same_budget && record.same_budget);
    assert_eq!(record.budget_address, baseline.budget_address);
    assert_eq!(record.payload, baseline.payload);
    assert_eq!(record.charged, baseline.charged);
    assert!(record.payload >= KEY_OUTER_LAYOUT.0);
}

fn key_parent_at(phase: TestHoldPhase) -> TestParentHold {
    parent_holds_for_tests().into_iter().find(|record| record.phase == phase).unwrap()
}

fn assert_key_child_release(baseline: TestParentHold, before: TestHoldPhase, after: TestHoldPhase) {
    let parents = (key_parent_at(before), key_parent_at(after));
    assert_key_parent_hold(parents.0, baseline);
    assert_key_parent_hold(parents.1, baseline);
    assert_eq!(parents.0.guard_address, parents.1.guard_address, "same resident parent lease spans child release");
    assert!(parents.1.importer_empty);
    assert_eq!(parents.1.terminals, (1, 1));
    let children = child_holds_for_tests();
    let before = children.iter().find(|record| record.phase == before).unwrap();
    let after = children.iter().find(|record| record.phase == after).unwrap();
    assert_eq!(before.same_budget, Some(true));
    assert_eq!(before.budget_address, baseline.budget_address);
    assert_eq!(after.budget_address, baseline.budget_address);
    assert!(before.payload.unwrap() > 0);
    let child_charged = before.charged.unwrap();
    assert_eq!(after.charged, None, "actual child ENTRY field absent, not aggregate-only inference");
    assert_eq!(after.payload, None);
    assert_eq!(before.used - after.used, child_charged);
    assert_eq!(parents.0.used, before.used);
    assert_eq!(parents.1.used, after.used);
    assert!(before.sequence < after.sequence && after.sequence < parents.1.sequence);
    assert!(parents.0.sequence < after.sequence);
}

fn assert_key_empty_handoff(baseline: TestParentHold, before: TestHoldPhase, after: TestHoldPhase) {
    let (before, after) = (key_parent_at(before), key_parent_at(after));
    assert_key_parent_hold(before, baseline);
    assert_key_parent_hold(after, baseline);
    assert_eq!(before.guard_address, after.guard_address, "same destination-owned guard borrowed twice");
    assert_eq!(before.used, after.used);
    assert!(!before.importer_empty && !after.importer_empty);
    assert_eq!(after.empty_guard_drops, before.empty_guard_drops + 1);
    assert!(before.sequence < after.sequence);
}

#[test]
fn key_candidate_late_exhaustion_preserves_x_after_first_file_success() {
    for outer in [false, true] {
        let mut entry = norm_candidate_ingress(false);
        let (_, _, data) = fixture();
        let count = entry.0.as_ref().unwrap().manifest.payload().tensors.len();
        assert!(count >= 2);
        assert_eq!(entry.0.as_ref().unwrap().importer.key_sponsor_remaining_for_tests(), Some(count));
        // Genuine construction already prepaid authenticated T, never a fake
        // two-call grant. Narrow only remaining permits after a real file copy.
        PublicSourceImport::reset_key_terminals_for_tests();
        let mut completed = 0;
        let mut exhausted = false;
        for (key, bytes) in data {
            let file = entry.0.as_ref().unwrap().manifest.payload().tensors[&key].public_q18.is_none();
            if completed == 1 && file {
                {
                    let pending = entry.0.as_mut().unwrap();
                    assert_eq!(pending.importer.completed_file_count_for_tests(), Some(1));
                    pending.importer.exhaust_key_sponsor_for_tests();
                }
                if outer {
                    assert!(matches!(entry.append(&key, 0, &bytes), Err(Error::Binding)));
                    assert!(entry.0.is_none());
                } else {
                    let pending = entry.0.as_mut().unwrap();
                    let diagnostic = pending.importer.append(&key, 0, &bytes).unwrap_err();
                    assert!(diagnostic.is_empty());
                    assert_eq!(diagnostic.capacity(), 0);
                    assert!(pending.importer.is_empty_for_tests());
                    assert_eq!(pending.importer.append(&key, 0, &bytes).unwrap_err(), "public source importer is retired");
                }
                assert_eq!(PublicSourceImport::key_file_publications_for_tests(), 1);
                assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
                exhausted = true;
                break;
            }
            entry.append(&key, 0, &bytes).unwrap();
            if file { completed += 1; }
            assert_eq!(entry.0.as_ref().unwrap().importer.key_terminal_entry_available_for_tests(), Some(true));
            assert_eq!(PublicSourceImport::key_terminals_for_tests(), (0, 0));
        }
        assert!(exhausted, "fixture must complete first noninline file, then attempt a second");
        drop(entry);
        assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
    }
}

#[test]
fn key_grant_tail_exact_one_short_and_overflow_use_genuine_original_ledger() {
    // Boundary is G's private producer only, NOT whole constructor/transition.
    for short in [false, true] {
        let owner = backing_candidate_pending(false, false);
        let calls = owner.manifest.payload().tensors.len();
        let grant = PublicSourceImport::key_grant_work_for_tests(calls).unwrap();
        let used = backing_source_used(&owner.original, owner.limits);
        let remaining = grant - u64::from(short);
        owner.original.prepay_compiler_metadata(&owner.controller,
            owner.limits.max_work - used - remaining).unwrap();
        let before = backing_source_used(&owner.original, owner.limits);
        let bytes = owner.root.budget().used_bytes();
        let result = PublicSourceImport::prepay_key_sponsor_for_tests(
            &owner.original, &owner.controller, calls,
        );
        if short {
            assert!(matches!(result, Err(Error::Bounds)));
            assert!(matches!(owner.original.lower_bootstrap_bytes(owner.limits), Err(original_source::Error::Burned)));
        } else {
            result.unwrap();
            assert_eq!(before.checked_add(grant).unwrap(), owner.limits.max_work);
            assert!(matches!(owner.original.lower_bootstrap_bytes(owner.limits), Err(original_source::Error::Work)));
        }
        assert_eq!(owner.root.budget().used_bytes(), bytes);
        // Importer is Legacy here; no authority was retrofitted into it.
        assert!(owner.importer.key_sponsor_remaining_for_tests().is_none());
    }
    let owner = backing_candidate_pending(false, false);
    let before = backing_source_used(&owner.original, owner.limits);
    assert!(matches!(PublicSourceImport::prepay_key_sponsor_for_tests(
        &owner.original, &owner.controller, usize::MAX,
    ), Err(Error::Bounds)));
    assert_eq!(backing_source_used(&owner.original, owner.limits), before);
}

#[test]
fn key_grant_foreign_original_controller_pair_changes_neither_ledger() {
    let first = backing_candidate_pending(false, false);
    let second = backing_candidate_pending(false, false);
    let a = backing_source_used(&first.original, first.limits);
    let b = backing_source_used(&second.original, second.limits);
    for (original, controller) in [(&first.original, &second.controller), (&second.original, &first.controller)] {
        assert!(matches!(PublicSourceImport::prepay_key_sponsor_for_tests(original, controller, 0), Err(Error::Bounds)));
    }
    assert_eq!(backing_source_used(&first.original, first.limits), a);
    assert_eq!(backing_source_used(&second.original, second.limits), b);
}

#[test]
fn key_candidate_counts_inline_completions_and_retires_only_unmoved_metadata() {
    let mut entry = norm_candidate_ingress(false);
    let (_, _, data) = fixture();
    PublicSourceImport::reset_key_terminals_for_tests();
    let count = entry.0.as_ref().unwrap().manifest.payload().tensors.len();
    for (index, (key, bytes)) in data.iter().enumerate() {
        entry.append(key, 0, bytes).unwrap();
        assert_eq!(entry.0.as_ref().unwrap().importer.key_sponsor_remaining_for_tests(), Some(count - index - 1));
    }
    assert_eq!(PublicSourceImport::key_terminals_for_tests(), (0, 0));
    assert_eq!(entry.0.as_ref().unwrap().importer.key_terminal_entry_available_for_tests(), Some(true));
    let mut guard = PendingRetirementGuard(entry.0.take());
    let Pending { directory, importer, original, manifest, raw, registry, imports, controller, root, .. }
        = guard.0.take().unwrap();
    let mut stage = compact_pending::ImportStage { importer: Some(importer), charge: Some(imports) };
    drop(guard); // original destination imports owns O before finish
    let public = stage.importer.take().unwrap().finish().unwrap();
    assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
    for (key, tensor) in &manifest.payload().tensors {
        if tensor.public_q18.is_none() {
            assert_eq!(public.file(key).unwrap().digest(), tensor.digest);
        }
    }
    // Successful files/directory escaped; R retired remaining metadata only.
    drop(public);
    assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
    drop((stage, directory, original, manifest, raw, registry, controller, root));
}

#[test]
fn key_candidate_only_new_permit_and_copy_refusals_have_empty_diagnostics() {
    for allocation in [false, true] {
        let mut entry = norm_candidate_ingress(false);
        let (_, _, data) = fixture();
        PublicSourceImport::reset_key_terminals_for_tests();
        for (key, bytes) in data {
            let file = entry.0.as_ref().unwrap().manifest.payload().tensors[&key].public_q18.is_none();
            if allocation && !file { entry.append(&key, 0, &bytes).unwrap(); continue; }
            let pending = entry.0.as_mut().unwrap();
            if allocation { PublicSourceImport::refuse_next_key_copy_for_tests(); }
            else { pending.importer.exhaust_key_sponsor_for_tests(); }
            let diagnostic = pending.importer.append(&key, 0, &bytes).unwrap_err();
            assert!(diagnostic.is_empty());
            assert_eq!(diagnostic.capacity(), 0);
            assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
            assert_eq!(pending.importer.append(&key, 0, &bytes).unwrap_err(), "public source importer is retired");
            break;
        }
    }
}

#[test]
fn key_candidate_later_writer_failure_keeps_old_nonempty_error_and_burns_once() {
    let mut entry = norm_candidate_ingress(false);
    let (_, _, data) = fixture();
    PublicSourceImport::reset_key_terminals_for_tests();
    for (key, bytes) in data {
        let file = entry.0.as_ref().unwrap().manifest.payload().tensors[&key].public_q18.is_none();
        if !file { entry.append(&key, 0, &bytes).unwrap(); continue; }
        assert!(bytes.len() >= 8);
        entry.append(&key, 0, &bytes[..4]).unwrap();
        let pending = entry.0.as_mut().unwrap();
        PublicSourceImport::observe_key_retirement_directory_for_tests(pending.directory.as_ref().unwrap());
        pending.importer.replace_incomplete_writer_for_tests();
        let diagnostic = pending.importer.append(&key, 1, &bytes[4..]).unwrap_err();
        assert!(!diagnostic.is_empty(), "existing writer failure must not become new empty diagnostic");
        assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
        assert!(PublicSourceImport::key_retirement_directory_live_for_tests().unwrap() >= 1);
        assert_eq!(pending.importer.append(&key, 1, &bytes[4..]).unwrap_err(), "public source importer is retired");
        break;
    }
}

#[test]
fn key_candidate_constructor_staging_refusal_burns_prepaid_sponsor_before_entry_guard() {
    let Pending { directory, importer, original, manifest, raw, limits, registry,
        mut imports, controller, root, .. } = backing_candidate_pending(false, false);
    drop(importer);
    let owners = SourceConstructionOwners {
        manifest: manifest.payload(), incoming: None, public: None,
        retained_baseline_bytes: root.budget().used_bytes() - registry.payload_bytes(),
    };
    let records = SourceRegistry::from_original_records_checked(&original, &owners, &registry, MAX_PROGRAM_BYTES).unwrap();
    let q = PublicSourceImport::construction_quote_candidate(&records, root.budget().used_bytes()).unwrap();
    q.admit(MAX_PROGRAM_BYTES).unwrap();
    imports.resize_payload(q.new_owned_peak_bytes).unwrap();
    let work = backing_source_used(&original, limits);
    let bytes = root.budget().used_bytes();
    PublicSourceImport::reset_key_terminals_for_tests();
    PublicSourceImport::refuse_next_preparation_for_tests();
    assert!(matches!(PublicSourceImport::new_checked_location_candidate(&records,
        &original, &controller, &imports, &root, directory.as_ref(), q.new_owned_peak_bytes), Err(Error::Allocation)));
    let grant = PublicSourceImport::key_grant_work_for_tests(records.source_records().len()).unwrap();
    assert_eq!(backing_source_used(&original, limits) - work,
        crate::replicated_decoder::public_source::NORM_ENTRY_WORK + grant);
    assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
    assert_eq!(root.budget().used_bytes(), bytes);
    assert_eq!(imports.payload_bytes(), q.new_owned_peak_bytes);
    let [before, after] = PublicSourceImport::preparation_holds_for_tests().unwrap();
    assert!(before.same_budget && after.same_budget);
    assert_eq!(before.budget_address, root.budget() as *const Budget as usize);
    assert_eq!(after.budget_address, before.budget_address);
    assert_eq!(after.guard_address, before.guard_address);
    assert_eq!(before.payload, PublicSourceImport::norm_entry_storage_bytes_for_tests());
    assert_eq!(after.payload, before.payload);
    assert_eq!(after.charged, before.charged);
    assert!(before.charged > before.payload);
    assert_eq!(after.used, before.used, "sponsor Drop cannot release the actual child ENTRY guard");
    assert_eq!(before.terminals, (0, 0));
    assert_eq!(after.terminals, (1, 1));
    assert!(before.sequence < after.sequence);
    assert_eq!(before.used - before.charged, bytes);
    assert_eq!(root.budget().used_bytes(), after.used - after.charged, "staged ENTRY releases only afterward");
    drop(records);
    drop((directory, original, manifest, raw, registry, imports, controller, root));
}

#[test]
fn key_candidate_old_prefix_and_ordinary_drop_keep_directory_live_during_retirement() {
    for wrapped in [false, true] {
        for refusal in [false, true] {
            let mut entry = norm_candidate_ingress(wrapped);
            PublicSourceImport::reset_key_terminals_for_tests();
            let baseline = key_parent_baseline(&entry);
            assert_eq!(baseline.terminals, (0, 0));
            assert_eq!(entry.0.as_ref().unwrap().importer.key_terminal_entry_available_for_tests(), Some(true));
            let directory = entry.0.as_ref().unwrap().directory.as_ref().unwrap();
            let weak = Arc::downgrade(directory);
            PublicSourceImport::observe_key_retirement_directory_for_tests(directory);
            if refusal {
                assert!(matches!(entry.append("foreign", 0, &[0; 4]), Err(Error::Binding)));
                assert!(matches!(entry.session(), Err(Error::Retired)));
            }
            drop(entry);
            assert_key_child_release(baseline,
                if refusal { TestHoldPhase::AppendBefore } else { TestHoldPhase::RetireBefore },
                TestHoldPhase::RetireAfter);
            if refusal {
                let refusal = key_parent_at(TestHoldPhase::AppendRefusal);
                assert_key_parent_hold(refusal, baseline);
                assert!(refusal.importer_empty);
                assert!(refusal.sequence < key_parent_at(TestHoldPhase::RetireAfter).sequence);
            }
            assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
            assert!(PublicSourceImport::key_retirement_directory_live_for_tests().unwrap() >= 1);
            // Wrapped location has its existing lifecycle owner; explicitly
            // retire that owner after R. No new grant pays directory backing.
            if let Some(directory) = weak.upgrade() { if wrapped { directory.retire().unwrap(); } }
        }
    }
}

#[test]
fn key_candidate_append_unwind_retires_before_outer_directory_and_imports() {
    let mut entry = norm_candidate_ingress(false);
    PublicSourceImport::reset_key_terminals_for_tests();
    let baseline = key_parent_baseline(&entry);
    let directory = entry.0.as_ref().unwrap().directory.as_ref().unwrap();
    PublicSourceImport::observe_key_retirement_directory_for_tests(directory);
    PublicSourceImport::unwind_next_append_for_tests();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = entry.append("foreign", 0, &[0; 4]);
    }));
    assert!(result.is_err());
    assert!(entry.0.is_none());
    assert_key_child_release(baseline, TestHoldPhase::AppendBefore, TestHoldPhase::RetireAfter);
    assert!(key_parent_at(TestHoldPhase::RetireBefore).importer_empty, "inner unwind already removed child");
    assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
    assert!(PublicSourceImport::key_retirement_directory_live_for_tests().unwrap() >= 1);
}

#[test]
fn key_candidate_compact_and_resident_initial_precheck_retire_guarded_owner() {
    for resident in [false, true] {
        let mut entry = norm_candidate_ingress(false);
        PublicSourceImport::reset_key_terminals_for_tests();
        let owner = entry.0.as_mut().unwrap();
        PublicSourceImport::observe_key_retirement_directory_for_tests(owner.directory.as_ref().unwrap());
        // Genuine foreign root tests mismatch; source/controller/import guards
        // remain original. Never turn a quote or foreign bytes into work credit.
        let original_root = std::mem::replace(&mut owner.root, OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap());
        let called = std::cell::Cell::new(false);
        if resident {
            assert!(matches!(entry.consume_resident_candidate(|_, _, _, _| { called.set(true); Ok(()) }), Err(Error::Binding)));
        } else {
            assert!(matches!(entry.consume_compact_candidate(|_, _, _, _, _| { called.set(true); Ok(()) }), Err(Error::Binding)));
        }
        assert!(!called.get());
        assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
        assert!(PublicSourceImport::key_retirement_directory_live_for_tests().unwrap() >= 1);
        drop(original_root);
    }
}

#[test]
fn key_candidate_test_adapter_transfers_guard_before_prebox_unwind() {
    let entry = norm_candidate_ingress(false);
    PublicSourceImport::reset_key_terminals_for_tests();
    let baseline = key_parent_baseline(&entry);
    let owner = entry.0.as_ref().unwrap();
    PublicSourceImport::observe_key_retirement_directory_for_tests(owner.directory.as_ref().unwrap());
    let trace = Trace::new(owner.root.budget());
    compact_pending::test_panic_before_box();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = entry.consume_compact_observed(&trace, |_, _, _, _, _| Ok(()));
    }));
    assert!(result.is_err());
    assert_key_empty_handoff(baseline, TestHoldPhase::AdapterBeforeEmpty, TestHoldPhase::AdapterAfterEmpty);
    assert_key_empty_handoff(baseline, TestHoldPhase::CompactBeforeEmpty, TestHoldPhase::CompactAfterEmpty);
    assert_key_child_release(baseline, TestHoldPhase::StageBeforeRetire, TestHoldPhase::StageAfterRetire);
    let (before, after) = compact_pending::test_empty_guard_handoff().unwrap();
    assert_eq!(after, before + 1, "empty guard destroyed before prebox fallibility/repricing");
    assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
    assert!(PublicSourceImport::key_retirement_directory_live_for_tests().unwrap() >= 1);
    assert!(trace.completion(Event::DirectorySlot) < trace.completion(Event::ControllerCharge));
}

#[test]
fn key_candidate_resident_empty_guard_retires_before_destination_fallibility() {
    let entry = norm_candidate_ingress(false);
    PublicSourceImport::reset_key_terminals_for_tests();
    let baseline = key_parent_baseline(&entry);
    let owner = entry.0.as_ref().unwrap();
    PublicSourceImport::observe_key_retirement_directory_for_tests(owner.directory.as_ref().unwrap());
    compact_pending::test_panic_before_box();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _ = entry.consume_resident_candidate(|_, _, _, _| Ok(()));
    }));
    assert!(result.is_err());
    assert_key_empty_handoff(baseline, TestHoldPhase::ResidentBeforeEmpty, TestHoldPhase::ResidentAfterEmpty);
    assert_key_child_release(baseline, TestHoldPhase::StageBeforeRetire, TestHoldPhase::StageAfterRetire);
    let (before, after) = compact_pending::test_empty_guard_handoff().unwrap();
    assert_eq!(after, before + 1);
    assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
    assert!(PublicSourceImport::key_retirement_directory_live_for_tests().unwrap() >= 1);
}

#[test]
fn key_candidate_expanded_empty_guard_precedes_finish_unwind() {
    let entry = norm_candidate_ingress_with_storage(false, "expanded");
    PublicSourceImport::reset_key_terminals_for_tests();
    let baseline = key_parent_baseline(&entry);
    let owner = entry.0.as_ref().unwrap();
    assert_eq!(owner.storage, crate::replicated_decoder::sdk::SourceStorage::Expanded);
    assert!(owner.directory.is_none());
    TEST_EXPANDED_FINISH_UNWIND.with(|flag| flag.set(true));
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| { let _ = entry.finish(); }));
    assert!(result.is_err());
    assert_key_empty_handoff(baseline, TestHoldPhase::ExpandedBeforeEmpty, TestHoldPhase::ExpandedAfterEmpty);
    let before_finish = key_parent_at(TestHoldPhase::ExpandedBeforeFinish);
    assert_key_parent_hold(before_finish, baseline);
    assert!(!before_finish.importer_empty);
    assert!(key_parent_at(TestHoldPhase::ExpandedAfterEmpty).sequence < before_finish.sequence);
    assert!(before_finish.sequence < key_parent_at(TestHoldPhase::StageBeforeRetire).sequence);
    assert_key_child_release(baseline, TestHoldPhase::StageBeforeRetire, TestHoldPhase::StageAfterRetire);
    assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
    // Expanded has no directory: charge/child/terminal observations above prove
    // retirement ordering. An unconfigured directory probe proves no lifetime.
    assert_eq!(PublicSourceImport::key_retirement_directory_live_for_tests(), None);
}

#[test]
fn key_candidate_expanded_incomplete_finish_refusal_keeps_destination_charge() {
    let entry = norm_candidate_ingress_with_storage(false, "expanded");
    PublicSourceImport::reset_key_terminals_for_tests();
    let baseline = key_parent_baseline(&entry);
    let owner = entry.0.as_ref().unwrap();
    assert_eq!(owner.storage, crate::replicated_decoder::sdk::SourceStorage::Expanded);
    assert!(owner.directory.is_none());
    assert!(matches!(entry.finish(), Err(Error::Binding)));
    // Phase presence proves this was actual importer.finish refusal, not an
    // earlier preflight failure or a manually assembled ImportStage adapter.
    assert_key_empty_handoff(baseline, TestHoldPhase::ExpandedBeforeEmpty, TestHoldPhase::ExpandedAfterEmpty);
    let refusal = key_parent_at(TestHoldPhase::ExpandedFinishRefusal);
    assert_key_parent_hold(refusal, baseline);
    assert!(refusal.importer_empty);
    assert_eq!(refusal.terminals, (1, 1));
    assert!(key_parent_at(TestHoldPhase::ExpandedBeforeFinish).sequence < refusal.sequence);
    assert!(refusal.sequence < key_parent_at(TestHoldPhase::StageAfterRetire).sequence);
    assert_key_child_release(baseline, TestHoldPhase::ExpandedBeforeEmpty, TestHoldPhase::StageAfterRetire);
    assert_eq!(refusal.guard_address, key_parent_at(TestHoldPhase::StageAfterRetire).guard_address);
    assert_eq!(PublicSourceImport::key_terminals_for_tests(), (1, 1));
    // Expanded has no directory; actual parent/child guards establish this
    // refusal's retirement ordering, not the unconfigured directory probe.
    assert_eq!(PublicSourceImport::key_retirement_directory_live_for_tests(), None);
}

#[test]
fn norm_candidate_ingress_reaches_both_consumers_without_claiming_finalizer_entry() {
    for wrapped in [false, true] {
        for resident in [false, true] {
            let mut entry = norm_candidate_ingress(wrapped);
            let (_, _, data) = fixture();
            for (key, bytes) in &data { entry.append(key, 0, bytes).unwrap(); }
            let pending = entry.0.as_ref().unwrap();
            pending.importer.require_contained_norms(pending.root.budget()).unwrap();
            let directory = Arc::clone(pending.directory.as_ref().unwrap());
            let called = std::cell::Cell::new(false);
            // Existing byte-cap seam refuses before boxing/finalization. A
            // norm marker is not permission to exercise the unfunded finalizer.
            let held = compact_pending::test_hold_remaining(&entry);
            if resident {
                assert!(matches!(entry.consume_resident_candidate(|_, _, _, _| {
                    called.set(true); Ok(())
                }), Err(Error::Bounds)));
            } else {
                assert!(matches!(entry.consume_compact_candidate(|_, _, _, _, _| {
                    called.set(true); Ok(())
                }), Err(Error::Bounds)));
            }
            assert!(!called.get());
            drop(held);
            if wrapped { directory.retire().unwrap(); }
            drop(directory);
        }
    }
}

#[test]
fn candidate_consumers_reject_legacy_pending_without_retroactive_norm_upgrade() {
    for wrapped in [false, true] {
        for resident in [false, true] {
            let pending = backing_candidate_pending(wrapped, true);
            let directory = Arc::clone(pending.directory.as_ref().unwrap());
            assert!(matches!(pending.importer.require_contained_norms(pending.root.budget()), Err(Error::Binding)));
            let entry = SourceRequestImport(Some(pending));
            let called = std::cell::Cell::new(false);
            if resident {
                assert!(matches!(entry.consume_resident_candidate(|_, _, _, _| {
                    called.set(true); Ok(())
                }), Err(Error::Binding)));
            } else {
                assert!(matches!(entry.consume_compact_candidate(|_, _, _, _, _| {
                    called.set(true); Ok(())
                }), Err(Error::Binding)));
            }
            assert!(!called.get());
            if wrapped { directory.retire().unwrap(); }
            drop(directory);
        }
    }
}

#[test]
fn norm_candidate_entry_storage_stays_with_importer_and_original_import_cover() {
    for wrapped in [false, true] {
        let mut entry = norm_candidate_ingress(wrapped);
        let Pending { directory, importer, original, manifest, raw, limits: _, storage: _,
            registry, imports, controller, root } = entry.0.take().unwrap();
        // This checks the real private contained owner AND its inseparable
        // Pending storage guard, not an aggregate-byte stand-in for authority.
        importer.require_contained_norms(root.budget()).unwrap();
        let used = root.budget().used_bytes();
        let import_charge = imports.charged_bytes();
        drop(importer);
        assert!(root.budget().used_bytes() < used);
        assert!(imports.is_for(root.budget()));
        assert_eq!(imports.charged_bytes(), import_charge);
        let directory = directory.unwrap();
        if wrapped { directory.retire().unwrap(); }
        drop((directory, original, manifest, raw, registry, imports, controller, root));
    }
}

#[test]
fn norm_candidate_entry_and_check_debit_refusals_preserve_original_guards() {
    let entry_work = crate::replicated_decoder::public_source::NORM_ENTRY_WORK;
    for wrapped in [false, true] {
        for remaining in [entry_work.checked_sub(1).unwrap(), entry_work] {
            let Pending { directory, importer, original, manifest, raw, limits, storage: _,
                registry, mut imports, controller, root } = backing_candidate_pending(wrapped, false);
            drop(importer);
            let owners = SourceConstructionOwners {
                manifest: manifest.payload(), incoming: None, public: None,
                retained_baseline_bytes: root.budget().used_bytes().checked_sub(registry.payload_bytes()).unwrap(),
            };
            let records = SourceRegistry::from_original_records_checked(&original, &owners, &registry, MAX_PROGRAM_BYTES).unwrap();
            let q = PublicSourceImport::construction_quote_candidate(&records, root.budget().used_bytes()).unwrap();
            q.admit(MAX_PROGRAM_BYTES).unwrap();
            imports.resize_payload(q.new_owned_peak_bytes).unwrap();
            let used_work = backing_source_used(&original, limits);
            let debit = limits.max_work.checked_sub(used_work).unwrap().checked_sub(remaining).unwrap();
            original.prepay_compiler_metadata(&controller, debit).unwrap();
            let bytes = root.budget().used_bytes();
            let import_charge = imports.charged_bytes();
            assert!(matches!(PublicSourceImport::new_checked_location_candidate(&records,
                &original, &controller, &imports, &root, directory.as_ref(), q.new_owned_peak_bytes), Err(Error::Bounds)));
            // Actual fixed ENTRY one-short refuses initial admission; exact
            // ENTRY funds exposed fixed traffic/storage then refuses G BEFORE
            // payload preparation or norm clone/check. Ordering is source-inspected, not
            // claimed from an unapproved allocator/check observer. Failed work
            // keeps existing burned semantics, no reset/refund/replay claim.
            assert!(matches!(original.lower_bootstrap_bytes(limits), Err(original_source::Error::Burned)));
            assert_eq!(root.budget().used_bytes(), bytes);
            assert!(imports.is_for(root.budget()));
            assert_eq!(imports.charged_bytes(), import_charge);
            drop(records);
            let directory = directory.unwrap();
            if wrapped { directory.retire().unwrap(); }
            drop((directory, original, manifest, raw, registry, imports, controller, root));
        }
    }
}

#[test]
fn backing_directory_identity_accepts_separate_coercions_and_rejects_distinct_owner() {
    for wrapped in [false, true] {
        let Pending { directory, importer, original, manifest, raw, limits: _, storage: _,
            registry, imports, controller, root } = backing_candidate_pending(wrapped, true);
        let directory = directory.unwrap();
        let public = importer.finish().unwrap();
        let q_pub = PublicSnapshotOwner::payload_bytes(&public).unwrap();
        let q_dir = 0; // Directory tail was paid before this acquisition.
        let sponsor = snapshot_directory::SourceBackingSponsor {
            tail: SourceBackingTail::prepay(&original, &controller, q_pub, q_dir).unwrap(),
            charge: root.charge_external(q_pub).unwrap(),
        };
        match directory.install_source_sponsor(sponsor) {
            Ok(()) => {},
            Err(_) => panic!("genuine source sponsor must install in empty eligible slot"),
        }
        let owner = PublicSnapshotOwner::from_reserved(public, PublicSnapshotReservation::Sponsored);
        let first = Arc::clone(&directory) as Arc<dyn pllm_core::public_file::SnapshotDirectory>;
        let second = Arc::clone(&directory) as Arc<dyn pllm_core::public_file::SnapshotDirectory>;
        let cloned = Arc::clone(&first);
        let concrete_clone = Arc::clone(&directory);
        // Ordinary separate coercions/clones express intended allocation
        // identity. CGU vtable duplication cannot be forced deterministically:
        // this regression does not promise failure under the old ptr::eq code.
        for erased in [&first, &second, &cloned] {
            assert!(std::ptr::addr_eq(erased.as_ref(),
                concrete_clone.as_ref() as &dyn pllm_core::public_file::SnapshotDirectory));
            assert!(owner.public.retains_directory(&concrete_clone));
            owner.check_budget(root.budget(), Some(&concrete_clone)).unwrap();
        }
        let distinct = if wrapped {
            let distinct = snapshot_directory::OwnedSnapshotDirectory::prepare(&original, &controller, &root).unwrap();
            distinct.start().unwrap();
            distinct
        } else {
            snapshot_directory::OwnedSnapshotDirectory::create(&original, &controller, &root).unwrap()
        };
        distinct.check_budget(root.budget()).unwrap();
        assert!(!owner.public.retains_directory(&distinct));
        assert!(matches!(owner.check_budget(root.budget(), Some(&distinct)), Err(Error::Binding)));
        drop((owner, first, second, cloned, concrete_clone));
        if wrapped { directory.retire().unwrap(); distinct.retire().unwrap(); }
        drop((directory, distinct, original, manifest, raw, registry, imports, controller, root));
    }
}

#[test]
fn backing_foreign_budget_rejected_with_empty_eligible_sponsor_slot() {
    for wrapped in [false, true] {
        let Pending { directory, importer, original, manifest, raw, limits: _, storage: _,
            registry, imports, controller, root } = backing_candidate_pending(wrapped, true);
        let directory = directory.unwrap();
        let public = importer.finish().unwrap();
        let q_pub = PublicSnapshotOwner::payload_bytes(&public).unwrap();
        let q_dir = 0; // Directory tail was paid before this acquisition.
        assert!(directory.source_sponsor_for_tests().is_none());
        let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
        let candidate = snapshot_directory::SourceBackingSponsor {
            tail: SourceBackingTail::prepay(&original, &controller, q_pub, q_dir).unwrap(),
            charge: foreign.charge_external(q_pub).unwrap(),
        };
        let identity = candidate.charge.budget() as *const Budget;
        let payload = candidate.charge.payload_bytes();
        let charged = candidate.charge.charged_bytes();
        let original_used = root.budget().used_bytes();
        let foreign_used = foreign.budget().used_bytes();
        let (error, candidate) = match directory.install_source_sponsor(candidate) {
            Err(rejected) => rejected,
            Ok(()) => panic!("foreign budget must not populate empty sponsor slot"),
        };
        assert!(matches!(error, Error::Binding));
        assert!(directory.source_sponsor_for_tests().is_none());
        assert_eq!(candidate.charge.budget() as *const Budget, identity);
        assert!(candidate.charge.is_for(foreign.budget()));
        assert_eq!(candidate.charge.payload_bytes(), payload);
        assert_eq!(candidate.charge.charged_bytes(), charged);
        assert_eq!(root.budget().used_bytes(), original_used);
        assert_eq!(foreign.budget().used_bytes(), foreign_used);
        drop(candidate);
        assert_eq!(root.budget().used_bytes(), original_used);
        assert_eq!(foreign.budget().used_bytes(), foreign_used - charged);
        assert!(directory.source_sponsor_for_tests().is_none());
        // Same still-empty slot accepts genuine same-budget sponsorship. This
        // distinguishes budget refusal from duplicate/retired/unstarted state.
        let accepted = snapshot_directory::SourceBackingSponsor {
            tail: SourceBackingTail::prepay(&original, &controller, q_pub, q_dir).unwrap(),
            charge: root.charge_external(q_pub).unwrap(),
        };
        match directory.install_source_sponsor(accepted) {
            Ok(()) => {},
            Err(_) => panic!("foreign refusal must leave eligible slot unchanged"),
        }
        directory.check_source_sponsor(root.budget()).unwrap();
        drop(public);
        if wrapped { directory.retire().unwrap(); }
        drop((directory, original, manifest, raw, registry, imports, controller, root, foreign));
    }
}

#[test]
fn backing_candidate_installs_once_and_rejections_return_original_charge() {
    for wrapped in [false, true] {
        let Pending { directory, importer, original, manifest, raw, limits: _, storage: _,
            registry, imports, controller, root } = backing_candidate_pending(wrapped, true);
        let directory = directory.unwrap();
        assert!(directory.source_sponsor_for_tests().is_none());
        let directory_prepaid = directory.directory_tail_for_tests().unwrap();
        let owner = PublicSnapshotOwner::finish_candidate(importer, &original, &controller, &imports, &root, &directory).unwrap();
        assert_eq!(directory.directory_tail_for_tests(), Some(directory_prepaid));
        owner.check_budget(root.budget(), Some(&directory)).unwrap();
        let installed = directory.source_sponsor_for_tests().unwrap();
        let q_pub = PublicSnapshotOwner::payload_bytes(&owner.public).unwrap();
        let q_dir = 0; // Later PUBLIC sponsorship cannot remint directory work.
        let expected = pllm_models::source_work::source_backing_tail_quote(
            pllm_models::source_work::SourceBackingBounds { q_pub, q_dir },
        ).unwrap().total_work().unwrap();
        assert_eq!(installed.0, expected);
        for foreign in [false, true] {
            let foreign_root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
            let payer = if foreign { &foreign_root } else { &root };
            let candidate = snapshot_directory::SourceBackingSponsor {
                tail: SourceBackingTail::prepay(&original, &controller, q_pub, q_dir).unwrap(),
                charge: payer.charge_external(q_pub).unwrap(),
            };
            let charged = candidate.charge.charged_bytes();
            let used = payer.budget().used_bytes();
            let (error, candidate) = match directory.install_source_sponsor(candidate) {
                Err(rejected) => rejected,
                Ok(()) => panic!("second/foreign sponsor must not replace installed source cover"),
            };
            assert!(matches!(error, Error::Binding));
            assert_eq!(candidate.charge.charged_bytes(), charged);
            assert!(candidate.charge.is_for(payer.budget()));
            assert_eq!(payer.budget().used_bytes(), used);
            assert_eq!(directory.source_sponsor_for_tests(), Some(installed));
            assert_eq!(directory.directory_tail_for_tests(), Some(directory_prepaid));
            drop(candidate);
            assert_eq!(payer.budget().used_bytes(), used - charged);
        }
        drop(owner);
        if wrapped { directory.retire().unwrap(); }
        drop((directory, original, manifest, raw, registry, imports, controller, root));
    }
}

#[test]
fn backing_candidate_source_file_and_paged_last_alias_keep_same_sponsor() {
    for wrapped in [false, true] {
        for last in 0..3 {
            let Pending { directory, importer, original, manifest, raw, limits: _, storage: _,
                registry, imports, controller, root } = backing_candidate_pending(wrapped, true);
            let directory = directory.unwrap();
            let weak = Arc::downgrade(&directory);
            let mut owner = PublicSnapshotOwner::finish_candidate(importer, &original, &controller, &imports, &root, &directory).unwrap();
            let installed = directory.source_sponsor_for_tests().unwrap();
            let mut alias = Some(Arc::clone(&owner.public));
            drop(alias.take());
            let mut files = Arc::get_mut(&mut owner.public).unwrap().take_files_for_tests();
            let mut file = Some(files.pop_first().expect("genuine imported files").1);
            drop(files);
            let snapshot = file.as_ref().unwrap();
            let mut reader = Some(pllm_core::paged::PagedMatrix::from_public_file(
                snapshot, snapshot.digest(), 1, usize::try_from(snapshot.size()).unwrap(),
                Arc::new(pllm_core::Executor::new(1, false).unwrap()),
            ).unwrap());
            alias = Some(Arc::clone(&owner.public));
            // F=0 ownership case after moving genuine files out (not a claim
            // that an empty source authenticates): direct public aliases cannot
            // rely solely on files for lifetime.
            if wrapped { directory.retire().unwrap(); }
            drop(owner);
            drop((directory, original, manifest, raw, registry, imports, controller, root));
            match last {
                0 => { drop(reader.take()); drop(file.take()); }
                1 => { drop(reader.take()); drop(alias.take()); }
                _ => { drop(file.take()); drop(alias.take()); }
            }
            let retained = weak.upgrade().expect("last real backing alias retains source sponsor");
            assert_eq!(retained.source_sponsor_for_tests(), Some(installed));
            drop(retained);
            drop((alias, file, reader));
            assert!(weak.upgrade().is_none(), "sponsor adds no source/root/directory cycle");
        }
    }
}

#[test]
fn backing_candidate_failed_finish_never_installs_and_legacy_never_sponsors() {
    for wrapped in [false, true] {
        let Pending { directory, importer, original, manifest, raw, limits: _, storage: _,
            registry, imports, controller, root } = backing_candidate_pending(wrapped, false);
        let directory = directory.unwrap();
        let used = root.budget().used_bytes();
        assert!(matches!(PublicSnapshotOwner::finish_candidate(importer, &original, &controller,
            &imports, &root, &directory), Err(Error::Binding)));
        assert!(directory.source_sponsor_for_tests().is_none());
        // Import reservation is intact through incomplete-payload cleanup.
        assert_eq!(root.budget().used_bytes(), used);
        assert!(imports.is_for(root.budget()));
        if wrapped { directory.retire().unwrap(); }
        drop((directory, original, manifest, raw, registry, imports, controller, root));

        let Pending { directory, importer, original, manifest, raw, limits: _, storage: _,
            registry, imports, controller, root } = backing_candidate_pending(wrapped, true);
        let directory = directory.unwrap();
        let owner = PublicSnapshotOwner::new(importer.finish().unwrap(), &root).unwrap();
        owner.check_budget(root.budget(), Some(&directory)).unwrap();
        assert!(directory.source_sponsor_for_tests().is_none());
        assert_eq!(owner.public.file(manifest.payload().tensors.iter()
            .find(|(_, tensor)| tensor.public_q18.is_none()).unwrap().0).unwrap().digest(),
            manifest.payload().tensors.values().find(|tensor| tensor.public_q18.is_none()).unwrap().digest);
        drop(owner);
        if wrapped { directory.retire().unwrap(); }
        drop((directory, original, manifest, raw, registry, imports, controller, root));
    }
}

// Existing allocation-free ledger query, reducing (never raising) its ceiling.
// Observation only: no issuance, refund, extra source or native-work counter.
fn backing_source_used(original: &OriginalSourcePlan, limits: original_source::Limits) -> u64 {
    let (mut low, mut high) = (0, limits.max_work);
    while low < high {
        let mid = low + (high - low) / 2;
        let mut query = limits;
        query.max_work = mid;
        match original.lower_bootstrap_bytes(query) {
            Err(original_source::Error::Work) => low = mid + 1,
            Ok(_) | Err(original_source::Error::Quote) => high = mid,
            Err(other) => panic!("genuine source ledger observation failed: {other:?}"),
        }
    }
    low.checked_sub(1).unwrap()
}

#[test]
fn backing_tail_is_scalar_and_paid_once_not_again_per_public_alias() {
    assert_eq!(size_of::<SourceBackingTail>(), size_of::<u64>());
    assert!(!std::mem::needs_drop::<SourceBackingTail>());
    for wrapped in [false, true] {
        let Pending { directory, importer, original, manifest, raw, limits, storage: _,
            registry, imports, controller, root } = backing_candidate_pending(wrapped, true);
        let directory = directory.unwrap();
        let directory_tail = directory.directory_tail_for_tests().unwrap();
        let import_bytes = imports.payload_bytes();
        let before = backing_source_used(&original, limits);
        let owner = PublicSnapshotOwner::finish_candidate(importer, &original, &controller,
            &imports, &root, &directory).unwrap();
        let after = backing_source_used(&original, limits);
        let installed = directory.source_sponsor_for_tests().unwrap();
        let public_bytes = PublicSnapshotOwner::payload_bytes(&owner.public).unwrap();
        let public_work = pllm_models::source_work::source_backing_tail_quote(
            pllm_models::source_work::SourceBackingBounds { q_pub: public_bytes, q_dir: 0 },
        ).and_then(|quote| quote.total_work()).unwrap();
        assert_eq!(installed, (public_work,
            public_bytes.checked_add(size_of::<OwnedExternalCharge>()).unwrap()));
        assert_eq!(directory.directory_tail_for_tests(), Some(directory_tail));
        owner.check_budget(root.budget(), Some(&directory)).unwrap();
        // Independently reconstruct BOTH other finalization debits from copied
        // inventory inputs, not observed debit outputs. Equality accounts for
        // the whole call and leaves no room for another directory prepayment.
        let (fixed, slot_count) = PUBLIC_FINALIZE_INPUTS.with(|state| state.get());
        assert!(fixed > 0 && slot_count > 0);
        let seed = pllm_models::source_work::source_finalize_seed_quote(
            pllm_models::source_work::SourceFinalizeBounds {
                protected_header: pllm_models::source_work::SourceControlBounds { visits: 64, logical_slot_bytes: fixed },
                quote: pllm_models::source_work::SourceControlBounds { visits: slot_count, logical_slot_bytes: fixed },
                debit_refusal: pllm_models::source_work::SourceControlBounds { visits: 16, logical_slot_bytes: fixed },
            },
        ).and_then(|quote| quote.total_work()).unwrap();
        let census = pllm_models::source_work::source_finalize_seed_quote(
            pllm_models::source_work::SourceFinalizeBounds {
                protected_header: pllm_models::source_work::SourceControlBounds { visits: 16, logical_slot_bytes: fixed },
                quote: pllm_models::source_work::SourceControlBounds {
                    visits: import_bytes.checked_mul(16).unwrap(),
                    logical_slot_bytes: import_bytes.checked_add(fixed).unwrap(),
                },
                debit_refusal: pllm_models::source_work::SourceControlBounds { visits: 16, logical_slot_bytes: fixed },
            },
        ).and_then(|quote| quote.total_work()).unwrap();
        assert_eq!(after.checked_sub(before).unwrap(),
            seed.checked_add(census).unwrap().checked_add(public_work).unwrap());
        let first = Arc::clone(&owner.public);
        let second = Arc::clone(&first);
        drop((owner, first, second));
        assert_eq!(backing_source_used(&original, limits), after);
        assert_eq!(directory.source_sponsor_for_tests(), Some(installed));
        assert_eq!(directory.directory_tail_for_tests(), Some(directory_tail));
        if wrapped { directory.retire().unwrap(); }
        drop((directory, original, manifest, raw, registry, imports, controller, root));
    }
}

#[test]
fn backing_install_refusal_preserves_binding_error_and_original_import_overlap() {
    let Pending { directory, importer, original, manifest, raw, limits, storage: _,
        registry, imports, controller, root } = backing_candidate_pending(true, true);
    let directory = directory.unwrap();
    // Real completed source, real retired pending location, no fabricated tail.
    directory.retire().unwrap();
    let before_bytes = root.budget().used_bytes();
    let before_work = backing_source_used(&original, limits);
    assert!(matches!(PublicSnapshotOwner::finish_candidate(importer, &original, &controller,
        &imports, &root, &directory), Err(Error::Binding)));
    assert_eq!(root.budget().used_bytes(), before_bytes,
        "failed candidate's new guards retire; original import guard stays live");
    assert!(imports.is_for(root.budget()));
    assert!(backing_source_used(&original, limits) > before_work,
        "paid source work never refunded by failed install cleanup");
    assert!(directory.source_sponsor_for_tests().is_none());
    drop((directory, original, manifest, raw, registry, imports, controller, root));
}

fn fixture() -> Fixture {
    let config=br#"{"model_type":"qwen2","hidden_size":2,"intermediate_size":2,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"vocab_size":3,"max_position_embeddings":16,"rms_norm_eps":0.000001,"hidden_act":"silu","tie_word_embeddings":false,"attention_bias":false,"rope_theta":10000.0}"#;
    let mut publisher = Publisher::new_with_policy(
        config,
        4,
        2,
        [31; 32],
        [32; 32],
        WeightMode::Public,
        ExecutionPolicy {
            range_policy: RangePolicy::Checked,
            max_abs_activation: 1,
            ..ExecutionPolicy::default()
        },
    )
    .unwrap();
    let mut data = Vec::new();
    for (key, shape) in publisher.shapes() {
        let n: usize = shape.iter().product();
        let value = if key.contains("norm") { 1f32 } else { 0f32 };
        let bytes = value.to_le_bytes().repeat(n);
        data.push((key.clone(), bytes));
    }
    for (key, bytes) in &data {
        publisher.append(key, 0, bytes).unwrap();
    }
    publisher.seal(&[0, 1, 0, 1]).unwrap();
    let raw = publisher.manifest().unwrap();
    (publisher, raw, data)
}

#[test]
fn pending_binding_refusal_retires_actual_slots_before_controller() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let (publisher, manifest_bytes, data) = fixture();
    let Pending {
        directory, importer, original, manifest, raw, limits, storage,
        registry, imports, controller, root,
    } = SourceRequestImport::new(&manifest_bytes).unwrap().0.take().unwrap();
    // Unrelated preparation owners retire before any marker is armed.
    drop(importer);
    drop(registry);
    drop(imports);
    drop(manifest);
    drop(publisher);
    drop(data);

    let mut changed: Manifest = serde_json::from_slice(&manifest_bytes).unwrap();
    check_source(&original, &changed).unwrap();
    changed.rows = changed.rows.checked_add(1).unwrap();
    assert!(matches!(check_source(&original, &changed), Err(Error::Binding)));
    // Inventory this actual DTO's backing, independently of the controller.
    // try_build adds its inline payload/control storage; no arbitrary guard
    // stands in for ownership of the changed Manifest.
    let backing = changed.schema.capacity()
        .checked_add(changed.config.capacity()).unwrap()
        .checked_add(source_registry::source_metadata_bytes(
            &changed.tensors, &changed.norms,
        ).unwrap()).unwrap();
    let manifest = root.charge_external(backing).unwrap()
        .try_build(|_| Ok(changed)).unwrap();
    drop(manifest_bytes);

    let budget_id = root.budget() as *const Budget as usize;
    assert_eq!(original.budget() as *const Budget as usize, budget_id);
    assert_eq!(raw.budget() as *const Budget as usize, budget_id);
    assert_eq!(manifest.budget() as *const Budget as usize, budget_id);
    assert!(controller.is_for(root.budget()));
    assert_eq!(controller.budget() as *const Budget as usize, budget_id);
    let controller_bytes = controller.charged_bytes();
    assert!(controller_bytes > 0);
    assert!(manifest.charged_bytes() >= backing + size_of::<Manifest>());
    assert!(directory.is_none());
    let counter = root.try_clone().unwrap();
    // Move the exact non-Clone controller, source and raw owners. Only this
    // counter clone and the trace remain outside the consuming entrance.
    let ingress = ingress::OwnedSourceIngress {
        directory, original, raw, limits, storage, controller, root,
    };
    assert_eq!(ingress.controller.charged_bytes(), controller_bytes);
    assert!(ingress.controller.is_for(counter.budget()));
    let trace = Arc::new(Trace {
        next: AtomicUsize::new(1),
        completed: std::array::from_fn(|_| AtomicUsize::new(0)),
        budget_id,
    });
    assert_eq!(trace.budget_id, counter.budget() as *const Budget as usize);
    assert!(matches!(
        ingress.into_pending_observed(manifest, &trace),
        Err(Error::Binding)
    ));
    let completed = trace.completed.each_ref().map(|event| event.load(Ordering::Relaxed));
    assert!(completed.iter().all(|&ordinal| ordinal != 0));
    let controller = completed[Event::ControllerCharge as usize];
    for event in [Event::ManifestSlot, Event::DirectorySlot, Event::OriginalSlot, Event::RawSlot] {
        assert!(completed[event as usize] < controller);
    }
    // Directory was None: its event certifies only Option-slot retirement,
    // never a directory pointee, compact custody or unwind completion.
    // Sensitivity (SOURCE only, no mutation run): early destructuring of this
    // SAME pending_transition body into directory/original/raw/limits/storage/
    // controller/root before checks reverses local retirement, placing controller
    // before raw/original on Binding. These actual-owner assertions would fail.
    drop(trace);
    drop(counter);
}

#[test]
fn native_entry_constructs_from_actual_config_and_files_before_request_two_ids() {
    let (mut publisher, raw, data) = fixture();
    let mut entry = SourceRequestImport::new(&raw).unwrap();
    let counter = entry.0.as_ref().unwrap().root.try_clone().unwrap();
    for (key, bytes) in &data {
        entry.append(key, 0, bytes).unwrap()
    }
    let request = entry.finish().unwrap();
    let program = Arc::clone(request.program());
    let session = serde_json::from_slice::<Manifest>(&raw).unwrap().session;
    let context = puma::Context::new(session, program.digest(), 0).unwrap();
    let parties = puma::prss::insecure_test_support::fresh_compound_parties(
        context,
        program.work_budget().limits().unwrap(),
    )
    .unwrap();
    let mut workers =
        parties.map(|runtime| program.source_request_worker(runtime, session).unwrap());
    while let Some(chunk) = publisher.next_chunk().unwrap() {
        for (worker, raw) in workers.iter_mut().zip(&chunk.shares) {
            let a: Vec<_> = raw
                .chunks_exact(16)
                .map(|x| u64::from_le_bytes(x[..8].try_into().unwrap()))
                .collect();
            let b: Vec<_> = raw
                .chunks_exact(16)
                .map(|x| u64::from_le_bytes(x[8..].try_into().unwrap()))
                .collect();
            worker
                .import_chunk(&chunk.key, chunk.offset, &a, &b)
                .unwrap();
        }
    }
    // No facade/registry/raw frontend owner remains; each original Worker must
    // alone retain source/config guards through the final selected feedback.
    drop(request);
    drop(program);
    let empty = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    // The fresh ingress retains E after ordinary owners retire; the clone
    // replaces the dropped root's inline metadata, not a second baseline.
    let retained = empty
        .budget()
        .used_bytes()
        .checked_add(source_union_quote().unwrap())
        .unwrap();
    assert!(counter.budget().used_bytes() > retained);
    let mut queue = Vec::new();
    for round in 0..100_000 {
        if workers.iter().all(Worker::complete) {
            break;
        }
        assert!(round + 1 < 100_000);
        if queue.is_empty() {
            for worker in &mut workers {
                let from = worker.party();
                if !worker.complete() {
                    for (to, frame) in worker.advance().unwrap() {
                        queue.push((from, to, frame));
                    }
                }
            }
        } else {
            for (from, to, frame) in std::mem::take(&mut queue) {
                for (dest, reply) in workers[to as usize]
                    .receive(frame.as_bytes(), from)
                    .unwrap()
                {
                    queue.push((to, dest, reply));
                }
            }
        }
    }
    let frames = workers.map(|worker| worker.finish_frame().unwrap());
    assert_eq!(counter.budget().used_bytes(), retained);
    assert_eq!(
        publisher
            .finish([&frames[0], &frames[1], &frames[2]])
            .unwrap(),
        vec![0, 0]
    );
}

#[test]
fn failed_source_append_burns_entry_and_no_precompiled_plan_can_replace_it() {
    let (_, raw, _) = fixture();
    let mut entry = SourceRequestImport::new(&raw).unwrap();
    assert!(entry.append("foreign.source", 0, &[0; 4]).is_err());
    assert!(matches!(entry.session(), Err(Error::Retired)));
    assert!(entry.finish().is_err());
}

#[test]
fn missing_source_is_not_late_admitted_as_an_empty_snapshot() {
    let (_, raw, _) = fixture();
    assert!(SourceRequestImport::new(&raw).unwrap().finish().is_err());
}

#[test]
fn genuine_source_rejects_foreign_counter_and_changed_workload_before_input_factories() {
    let (_, raw, _) = fixture();
    let owner = SourceRequestImport::new(&raw).unwrap().0.take().unwrap();
    let foreign = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let guard = foreign.charge_external(0).unwrap();
    let owners = SourceConstructionOwners {
        manifest: owner.manifest.payload(),
        incoming: None,
        public: None,
        retained_baseline_bytes: 0,
    };
    assert!(matches!(
        SourceRegistry::from_original_records_checked(
            &owner.original,
            &owners,
            &guard,
            MAX_PROGRAM_BYTES
        ),
        Err(Error::Binding)
    ));
    let mut changed: Manifest = serde_json::from_slice(&raw).unwrap();
    changed.rows += 1;
    let owners = SourceConstructionOwners {
        manifest: &changed,
        incoming: None,
        public: None,
        retained_baseline_bytes: 0,
    };
    assert!(matches!(
        SourceRegistry::from_original_records_checked(
            &owner.original,
            &owners,
            &owner.registry,
            MAX_PROGRAM_BYTES
        ),
        Err(Error::Binding)
    ));
}

#[test]
fn genuine_import_prequote_exact_and_one_short_preserve_record_and_original_counter() {
    for short in [true, false] {
        let (_, raw, data) = fixture();
        let mut entry = SourceRequestImport::new(&raw).unwrap();
        for (key, bytes) in &data {
            entry.append(key, 0, bytes).unwrap();
        }
        let Pending {
            importer,
            original,
            manifest,
            mut imports,
            registry,
            root,
            ..
        } = entry.0.take().unwrap();
        let public = Arc::new(importer.finish().unwrap());
        let owners = SourceConstructionOwners {
            manifest: manifest.payload(),
            incoming: None,
            public: Some(&public),
            retained_baseline_bytes: root.budget().used_bytes() - registry.payload_bytes(),
        };
        let checked = SourceRegistry::from_original_checked(
            &original,
            &owners,
            &public,
            &registry,
            MAX_PROGRAM_BYTES,
        )
        .unwrap();
        let quote =
            quote_imports(&original, manifest.payload(), &checked, &public, &imports).unwrap();
        imports
            .resize_payload(quote.payload_bytes - usize::from(short))
            .unwrap();
        let result = create_inputs(
            original,
            manifest.payload(),
            &checked,
            Arc::clone(&public),
            imports,
        );
        if short {
            assert!(matches!(result, Err(Error::Bounds)));
        } else {
            let created = result.unwrap();
            assert_eq!(created.builder.original_inputs.len(), 1);
            assert_eq!(
                created.builder.nodes[0].lanes,
                manifest
                    .payload()
                    .tensors
                    .iter()
                    .find(|(_, v)| v.public_q18.is_none())
                    .unwrap()
                    .1
                    .shape
                    .iter()
                    .product::<usize>()
            );
            assert!(created.charge.is_for(root.budget()));
        }
    }
}

#[test]
fn cancellation_keeps_genuine_source_guard_until_the_last_original_worker() {
    let (_, raw, data) = fixture();
    let mut entry = SourceRequestImport::new(&raw).unwrap();
    let counter = entry.0.as_ref().unwrap().root.try_clone().unwrap();
    let empty = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
    let retained = empty
        .budget()
        .used_bytes()
        .checked_add(source_union_quote().unwrap())
        .unwrap();
    for (key, bytes) in &data {
        entry.append(key, 0, bytes).unwrap();
    }
    let request = entry.finish().unwrap();
    let program = Arc::clone(request.program());
    let session = [96; 32];
    let context = puma::Context::new(session, program.digest(), 0).unwrap();
    let runtimes = puma::prss::insecure_test_support::fresh_compound_parties(
        context,
        program.work_budget().limits().unwrap(),
    )
    .unwrap();
    let mut workers =
        runtimes.map(|runtime| program.source_request_worker(runtime, session).unwrap());
    drop(request);
    drop(program);
    for worker in &mut workers {
        worker.cancel();
        assert!(worker.retired());
    }
    assert!(counter.budget().used_bytes() > retained);
    let [a, b, c] = workers;
    drop(a);
    drop(b);
    assert!(counter.budget().used_bytes() > retained);
    drop(c);
    assert_eq!(counter.budget().used_bytes(), retained);
}
