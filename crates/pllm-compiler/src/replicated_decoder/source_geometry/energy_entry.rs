//! Sealed, originally prepaid preparation only. No ingress or numeric continuation.
use super::*;

#[path = "energy_entry/header_entry.rs"]
mod header_entry;

// Private child plus ingress-only parent re-export restrict effective visibility.
// All five owners and their existing declaration-order destruction stay intact.
#[repr(transparent)]
pub(in crate::replicated_decoder) struct PreparedEnergyGeometry {
    geometry: GeometryOwner,
}

const G: usize = size_of::<GeometryOwner>();
const P: usize = size_of::<PreparedEnergyGeometry>();
const RG: usize = size_of::<Result<GeometryOwner, Error>>();
const RP: usize = size_of::<Result<PreparedEnergyGeometry, Error>>();
const E: usize = size_of::<Error>();
const R: usize = super::super::raw_owner::ENERGY_FIRST_NORM_RESULT_BYTES;
const A: usize = size_of::<&mut PreparedEnergyGeometry>();
const B: usize = size_of::<&mut GeometryOwner>();

// Transparent payload alone does NOT establish Result niche equivalence.
// A failed target gate requires review, never padding or a changed legacy layout.
const _: () = assert!(P == G);
const _: () = assert!(RP == RG);

const fn checked_add(a: usize, b: usize) -> usize {
    match a.checked_add(b) {
        Some(value) => value,
        None => panic!("energy entry layout overflow"),
    }
}

const fn checked_mul(a: usize, b: usize) -> usize {
    match a.checked_mul(b) {
        Some(value) => value,
        None => panic!("energy entry layout overflow"),
    }
}

const fn checked_sum<const N: usize>(parts: [usize; N]) -> usize {
    let mut total = 0;
    let mut i = 0;
    while i < N {
        total = checked_add(total, parts[i]);
        i += 1;
    }
    total
}

const fn checked_work(value: usize) -> u64 {
    // TryFrom is not const on Rust 1.85.1. Check before the narrowing cast.
    assert!((value as u128) <= u64::MAX as u128, "energy entry work overflow");
    value as u64
}

// ScalarDirectDestinationV1 plus reviewed single-field drop-forwarding row.
// K=1, V=16 construction + 11 future refusal + 11 drop = 38.
// Existing Raw fees remain intact; no old assembly/retirement body is repriced.
const SPONSOR_P: usize = checked_sum([
    checked_mul(5, G), checked_mul(2, P), checked_mul(3, RP),
    checked_mul(4, E), checked_mul(3, R), checked_mul(3, A), checked_mul(4, B),
]);
const SPONSOR_S: usize = checked_sum([G, P, RP, E, R, A, B]);
const SPONSOR_WORK: u64 = checked_work(checked_add(39, SPONSOR_P));
const ENERGY_RAW_ENTRY_BYTES: usize = checked_add(RAW_IMPORT_ENTRY_BYTES, SPONSOR_S);
const ENERGY_RAW_ENTRY_WORK: u64 = match RAW_IMPORT_ENTRY_WORK.checked_add(SPONSOR_WORK) {
    Some(value) => value,
    None => panic!("energy raw entry work overflow"),
};

// No custom Drop: one live wrapper forwards to unchanged GeometryOwner drop.
// New logical &mut wrapper/field slots (A+B) die after argument transfer BEFORE
// that boundary can release controller. This is logical, not physical stack/RSS.
// Every new slot stays controller-backed; no collection, split or reusable credit.
impl PreparedEnergyGeometry {
    pub(in crate::replicated_decoder) fn prepare(
        experiment: &[u8], config: &[u8], rows: usize, outputs: usize,
    ) -> Result<Self, Error> {
        Self::prepare_impl(experiment, config, rows, outputs, false)
    }

    fn prepare_impl(
        experiment: &[u8], config: &[u8], rows: usize, outputs: usize,
        candidate_directory: bool,
    ) -> Result<Self, Error> {
        const EXTRA_BYTES: usize = ENERGY_RAW_ENTRY_BYTES;
        const EXTRA_WORK: u64 = ENERGY_RAW_ENTRY_WORK;
        geometry_prepare_body!(
            experiment, config, rows, outputs, candidate_directory,
            EXTRA_BYTES, EXTRA_WORK,
            |original, imported_experiment, limits, controller, root| {
                let geometry = GeometryOwner {
                    original, experiment: imported_experiment, limits, controller, root,
                };
                let prepared = Self { geometry };
                Ok(prepared)
            }
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Same small public metadata pattern as source_geometry_tests. No weights,
    // ingestion, private tensors, activation or model-file access.
    const CONFIG: &[u8] = br#"{"model_type":"qwen2","hidden_size":2,"intermediate_size":2,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"vocab_size":3,"max_position_embeddings":16,"rms_norm_eps":0.000001,"hidden_act":"silu","tie_word_embeddings":false,"attention_bias":false,"rope_theta":10000.0}"#;

    fn experiment(storage: &str) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "schema": "pllm.experiment.v1", "name": "geometry-owner",
            "pipeline": {"model": {"source": "original-tiny-source"}, "components": {
                "linear": {"component": crate::replicated_decoder::sdk::PROTOCOL,
                    "params": {"weights": "public", "range_policy": "checked",
                        "max_abs_activation": 1, "storage": storage}}}},
            "deployment": {"kind": "local", "root": "."},
            "budget": {"requests": 1, "max_input_tokens": 4, "max_new_tokens": 2}
        })).unwrap()
    }

    fn prepare() -> PreparedEnergyGeometry {
        PreparedEnergyGeometry::prepare(&experiment("compact"), CONFIG, 4, 2).unwrap()
    }

    #[test]
    fn energy_entry_actual_layout_and_independent_typed_event_oracle() {
        let g = size_of::<GeometryOwner>();
        let p = size_of::<PreparedEnergyGeometry>();
        let rp = size_of::<Result<PreparedEnergyGeometry, Error>>();
        let e = size_of::<Error>();
        let r = super::super::super::raw_owner::ENERGY_FIRST_NORM_RESULT_BYTES;
        let a = size_of::<&mut PreparedEnergyGeometry>();
        let b = size_of::<&mut GeometryOwner>();
        assert_eq!(p, g);
        assert_eq!(rp, size_of::<Result<GeometryOwner, Error>>());
        // Independent row expansion: (helper calls, visits, read/write bytes,
        // distinct live slots). No production coefficient/helper reuse.
        let rows = [
            (0, 4, g + g + g, g), // named geometry endpoint and retirement
            (0, 4, g + g, p),     // wrapper field assembly
            (0, 4, p + rp, rp),   // success Result construction
            (0, 2, rp, 0),        // outward Read/Return
            (0, 2, p + rp, 0),    // moved-from slots, not second owner drops
            (0, 11, e + e + e + e + r + r + r, e + r), // future refusal
            (0, 2, a, a),         // wrapper borrow Live/Write
            (0, 4, a + b, b),     // field borrow Live/Read/Project/Write
            (0, 2, b + b, 0),     // old destructor argument transfer
            (0, 2, b + a, 0),     // NEW borrows dead BEFORE destructor boundary
            (1, 1, 0, 0),         // unchanged GeometryOwner destruction
        ];
        let (mut k, mut v, mut bytes, mut slots) = (0usize, 0usize, 0usize, 0usize);
        for (calls, visits, traffic, live) in rows {
            k = k.checked_add(calls).unwrap();
            v = v.checked_add(visits).unwrap();
            bytes = bytes.checked_add(traffic).unwrap();
            slots = slots.checked_add(live).unwrap();
        }
        assert_eq!((k, v), (1, 38));
        assert_eq!(SPONSOR_P, bytes);
        assert_eq!(SPONSOR_S, slots);
        assert_eq!(ENERGY_RAW_ENTRY_BYTES,
            RAW_IMPORT_ENTRY_BYTES.checked_add(slots).unwrap());
        assert_eq!(ENERGY_RAW_ENTRY_WORK, RAW_IMPORT_ENTRY_WORK.checked_add(
            u64::try_from(k + v + bytes).unwrap()).unwrap());
    }

    #[test]
    fn energy_entry_default_source_expansion_and_constants_unchanged() {
        let source = include_str!("../source_geometry.rs");
        assert_eq!(source.matches("macro_rules! geometry_prepare_body").count(), 1);
        assert_eq!(source.matches("source_policy::admitted_choice(").count(), 1);
        assert_eq!(source.matches("prepay_compiler_metadata(").count(), 1);
        assert!(source.contains("Self::prepare_with_entry::<0,0>(experiment, config, rows, outputs, false)"));
        assert!(source.contains("Self::prepare_with_entry::<0,0>(experiment, config, rows, outputs, true)"));
        assert!(source.contains("Self::prepare_with_entry::<RAW_IMPORT_ENTRY_BYTES,RAW_IMPORT_ENTRY_WORK>(experiment,config,rows,outputs,false)"));
        assert!(source.contains("mod energy_entry;\npub(super) use energy_entry::PreparedEnergyGeometry;"));
        let mut previous = 0;
        for event in [
            "if $experiment.is_empty()", "OwnedBudget::new(",
            "geometry_controller_floor()?", ".charge_external(controller_bytes)",
            "let $imported_experiment = import_json(", "let config = import_json(",
            "let workload = DecoderWorkload", "source_policy::admitted_choice(",
            "if storage != SourceStorage::Compact", "let $original = if",
            "$original.prepay_compiler_metadata(", "$finish\n",
        ] {
            let offset = source[previous..].find(event).unwrap();
            previous += offset + event.len();
        }
        let child = include_str!("energy_entry.rs").split("#[cfg(test)]").next().unwrap();
        assert_eq!(child.matches("let prepared = Self { geometry };").count(), 1);
        assert!(!child.contains("impl Drop"));
        assert!(!child.contains("impl Clone"));
        assert!(!child.contains("impl std::ops::Deref"));
        let input = experiment("compact");
        let ordinary = GeometryOwner::prepare(&input, CONFIG, 4, 2).unwrap();
        let default = GeometryOwner::prepare_with_entry::<0, 0>(&input, CONFIG, 4, 2, false).unwrap();
        assert_eq!(ordinary.controller.payload_bytes(), default.controller.payload_bytes());
        assert_eq!(ordinary.plan().digest(), default.plan().digest());
        let raw = GeometryOwner::prepare_raw_entry(&input, CONFIG, 4, 2).unwrap();
        let specialized = GeometryOwner::prepare_with_entry::<RAW_IMPORT_ENTRY_BYTES, RAW_IMPORT_ENTRY_WORK>(
            &input, CONFIG, 4, 2, false,
        ).unwrap();
        assert_eq!(raw.controller.payload_bytes(), specialized.controller.payload_bytes());
        assert_eq!(raw.plan().digest(), specialized.plan().digest());
        assert_eq!(raw.controller.payload_bytes(), ordinary.controller.payload_bytes() + RAW_IMPORT_ENTRY_BYTES);
    }

    #[test]
    fn energy_entry_small_metadata_retains_all_owners_without_factories() {
        let headers = HEADER_FACTORIES.with(|n| n.get());
        let directories = snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
        let raw = GeometryOwner::prepare_raw_entry(&experiment("compact"), CONFIG, 4, 2).unwrap();
        let prepared = prepare();
        let geometry = &prepared.geometry;
        assert_eq!(geometry.original.raw_configuration(), CONFIG);
        assert_eq!(geometry.original.plan().digest(), raw.original.plan().digest());
        assert_eq!(geometry.limits.max_work, raw.limits.max_work);
        assert!(std::ptr::eq(geometry.original.budget(), geometry.root.budget()));
        assert!(std::ptr::eq(geometry.experiment.budget(), geometry.root.budget()));
        assert!(geometry.controller.is_for(geometry.root.budget()));
        assert_eq!(geometry.controller.payload_bytes(), raw.controller.payload_bytes() + SPONSOR_S);
        assert!(geometry.root.budget().used_bytes() >= geometry.controller.charged_bytes());
        assert!(geometry.root.budget().admitted_peak_bytes() >= geometry.root.budget().used_bytes());
        assert_eq!(HEADER_FACTORIES.with(|n| n.get()), headers);
        assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(), directories);
        let observer = geometry.root.try_clone().unwrap();
        drop(prepared);
        assert_eq!(observer.budget().used_bytes(),
            OwnedBudget::resources().unwrap().initial_reserved_bytes);
        assert_eq!(HEADER_FACTORIES.with(|n| n.get()), headers);
        assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(), directories);
    }

    #[test]
    fn energy_entry_actual_fee_exact_remainder_and_one_short_burn() {
        // Historical prepaid_work is used ONLY on a freshly prepared root with
        // known single entry debit. No fabricated remaining-ledger API.
        let prepared = prepare();
        let geometry = &prepared.geometry;
        let remaining = geometry.limits.max_work
            .checked_sub(geometry.original.resources().prepaid_work).unwrap()
            .checked_sub(ENERGY_RAW_ENTRY_WORK).unwrap();
        let retained = geometry.root.budget().used_bytes();
        geometry.original.prepay_compiler_metadata(&geometry.controller, remaining).unwrap();
        assert!(matches!(geometry.original.prepay_compiler_metadata(&geometry.controller, 1),
            Err(original_source::Error::Work)));
        assert!(matches!(geometry.original.prepay_compiler_metadata(&geometry.controller, 0),
            Err(original_source::Error::Burned)));

        // Exercise the actual entry fee at exact/one-short Original allowance,
        // using the shared genuine issuer with its entry debit disabled only by
        // the already-existing private const specialization. No energy wrapper
        // is fabricated from these test owners, and no production hook is added.
        for one_short in [false, true] {
            let geometry = GeometryOwner::prepare_with_entry::<ENERGY_RAW_ENTRY_BYTES, 0>(
                &experiment("compact"), CONFIG, 4, 2, false,
            ).unwrap();
            let remaining = geometry.limits.max_work
                .checked_sub(geometry.original.resources().prepaid_work).unwrap();
            let prior = remaining.checked_sub(ENERGY_RAW_ENTRY_WORK).unwrap()
                .checked_add(u64::from(one_short)).unwrap();
            geometry.original.prepay_compiler_metadata(&geometry.controller, prior).unwrap();
            let retained = geometry.root.budget().used_bytes();
            let debit = geometry.original.prepay_compiler_metadata(
                &geometry.controller, ENERGY_RAW_ENTRY_WORK,
            );
            if one_short {
                assert!(matches!(debit, Err(original_source::Error::Work)));
                assert!(matches!(geometry.original.prepay_compiler_metadata(&geometry.controller, 0),
                    Err(original_source::Error::Burned)));
            } else {
                debit.unwrap();
                assert!(matches!(geometry.original.prepay_compiler_metadata(&geometry.controller, 1),
                    Err(original_source::Error::Work)));
            }
            assert_eq!(geometry.root.budget().used_bytes(), retained);
        }
        assert_eq!(geometry.root.budget().used_bytes(), retained);

        let prepared = prepare();
        let geometry = &prepared.geometry;
        let remaining = geometry.limits.max_work
            .checked_sub(geometry.original.resources().prepaid_work).unwrap()
            .checked_sub(ENERGY_RAW_ENTRY_WORK).unwrap();
        geometry.original.prepay_compiler_metadata(&geometry.controller, remaining + 1).unwrap_err();
        assert!(matches!(geometry.original.prepay_compiler_metadata(&geometry.controller, 0),
            Err(original_source::Error::Burned)));
    }

    #[test]
    fn energy_entry_controller_exact_one_short_and_release() {
        let payload = geometry_controller_floor().unwrap()
            + additional_controller_bytes().unwrap() + ENERGY_RAW_ENTRY_BYTES;
        let total = payload.checked_add(size_of::<OwnedExternalCharge>()).unwrap();
        let initial = OwnedBudget::resources().unwrap().initial_reserved_bytes;
        let limit = initial.checked_add(total).unwrap();
        let exact = OwnedBudget::new(limit).unwrap();
        let charge = exact.charge_external(payload).unwrap();
        assert_eq!(charge.payload_bytes(), payload);
        assert_eq!(exact.budget().used_bytes(), limit);
        drop(charge);
        assert_eq!(exact.budget().used_bytes(), initial);
        let short = OwnedBudget::new(limit - 1).unwrap();
        assert!(short.charge_external(payload).is_err());
        assert_eq!(short.budget().used_bytes(), initial);
    }

    #[test]
    fn energy_entry_prefix_refusals_preserve_raw_errors_and_skip_assembly() {
        let input = experiment("compact");
        let expanded = experiment("expanded");
        let headers = HEADER_FACTORIES.with(|n| n.get());
        let directories = snapshot_directory::OwnedSnapshotDirectory::factories_for_tests();
        let oversized = vec![b'x'; (32 << 10) + 1];
        let oversized_config = vec![b'x'; source_policy::CONFIG_BYTES + 1];
        for (experiment, config, rows, outputs) in [
            (&b""[..], CONFIG, 4, 2), (oversized.as_slice(), CONFIG, 4, 2),
            (input.as_slice(), &b""[..], 4, 2),
            (input.as_slice(), oversized_config.as_slice(), 4, 2),
            (&b"x"[..], CONFIG, 4, 2), (input.as_slice(), &b"x"[..], 4, 2),
            (expanded.as_slice(), CONFIG, 4, 2), (input.as_slice(), CONFIG, 4, 1),
            (input.as_slice(), CONFIG, 0, 2), (input.as_slice(), CONFIG, 32, 2),
        ] {
            let raw = GeometryOwner::prepare_raw_entry(experiment, config, rows, outputs).err().unwrap();
            let energy = PreparedEnergyGeometry::prepare(experiment, config, rows, outputs).err().unwrap();
            assert_eq!(raw, energy);
        }
        // Shared body with ordinary test-local final assembly marker. No new
        // production fault hook or alternative energy constructor is introduced.
        fn refused_at_debit(reached: &mut bool) -> Result<GeometryOwner, Error> {
            let input = experiment("compact");
            let experiment = input.as_slice();
            let config = CONFIG;
            let rows = 4;
            let outputs = 2;
            let candidate = false;
            const BYTES: usize = ENERGY_RAW_ENTRY_BYTES;
            const WORK: u64 = u64::MAX;
            geometry_prepare_body!(experiment, config, rows, outputs, candidate, BYTES, WORK,
                |original, imported, limits, controller, root| {
                    *reached = true;
                    Ok(GeometryOwner { original, experiment: imported, limits, controller, root })
                }
            )
        }
        let mut reached = false;
        assert!(matches!(refused_at_debit(&mut reached), Err(Error::Bounds)));
        assert!(!reached);
        assert_eq!(HEADER_FACTORIES.with(|n| n.get()), headers);
        assert_eq!(snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(), directories);
    }

    #[test]
    fn energy_entry_unwind_releases_whole_geometry_without_continuation() {
        let prepared = prepare();
        let observer = prepared.geometry.root.try_clone().unwrap();
        let retained = observer.budget().used_bytes();
        assert!(retained > 0);
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _owned = prepared;
            panic!("test-only synchronous unwind");
        }));
        assert!(result.is_err());
        assert_eq!(observer.budget().used_bytes(),
            OwnedBudget::resources().unwrap().initial_reserved_bytes);
        // No assertion about panic-runtime fuel, physical stack or async cancel.
    }
}
