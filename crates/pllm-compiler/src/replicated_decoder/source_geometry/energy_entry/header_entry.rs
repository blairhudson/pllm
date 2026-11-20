//! One originally funded raw-header attempt; opaque terminal custody only.
use super::*;
#[cfg(test)]
use crate::replicated_decoder::program::source_entry::ingress::append_retirement_support;

#[repr(transparent)]
pub(in crate::replicated_decoder) struct HeaderPrepared {
    geometry: GeometryOwner,
}

pub(in crate::replicated_decoder) struct EnergyHeaderOutcome {
    state: EnergyHeaderState,
}

enum EnergyHeaderState {
    Ready { header: SourceHeaderEntry },
    Refused { error: Error, geometry: GeometryOwner },
}

const _: () = assert!(size_of::<HeaderPrepared>() == size_of::<GeometryOwner>());
const _: () = assert!(size_of::<Result<HeaderPrepared, Error>>() == size_of::<Result<GeometryOwner, Error>>());
const _: () = assert!(size_of::<usize>() <= size_of::<u64>());

#[cfg(test)]
const TAU: usize = 1;
#[cfg(not(test))]
const TAU: usize = 0;

const fn header_add64(a: u64, b: u64) -> u64 {
    match a.checked_add(b) {
        Some(n) => n,
        None => panic!("header work overflow"),
    }
}

// All symbols denote actual nominal types, including whole-enum padding.
const HG: usize = size_of::<GeometryOwner>();
const HP: usize = size_of::<HeaderPrepared>();
const HRP: usize = size_of::<Result<HeaderPrepared, Error>>();
const HH: usize = size_of::<SourceHeaderEntry>();
const HS: usize = size_of::<RawHeaderStage>();
const HR: usize = size_of::<Result<RawHeaderStage, Error>>();
const HT: usize = size_of::<EnergyHeaderState>();
const HO: usize = size_of::<EnergyHeaderOutcome>();
const HE: usize = size_of::<Error>();
const HZ: usize = size_of::<[u8; 32]>();
const HB: usize = size_of::<bool>();
const HJ: usize = size_of::<u8>();
const HN: usize = size_of::<usize>();
const HU: usize = size_of::<u64>();
const HI: usize = size_of::<std::num::TryFromIntError>();
const HX: usize = size_of::<Result<usize, std::num::TryFromIntError>>();
const HQ: usize = size_of::<&GeometryOwner>();
const AP: usize = size_of::<&mut HeaderPrepared>();
const AG: usize = size_of::<&mut GeometryOwner>();
const AH: usize = size_of::<&mut SourceHeaderEntry>();
const AS: usize = size_of::<&mut RawHeaderStage>();
const AR: usize = size_of::<&mut Result<RawHeaderStage, Error>>();
const AT: usize = size_of::<&mut EnergyHeaderState>();
const AO: usize = size_of::<&mut EnergyHeaderOutcome>();
const AE: usize = size_of::<&mut Error>();
const GF: usize = header_terms([
    (1,size_of::<OriginalSourcePlan>()),(1,size_of::<OwnedCharged<json::ImportedValue>>()),
    (1,size_of::<original_source::Limits>()),(1,size_of::<OwnedExternalCharge>()),(1,size_of::<OwnedBudget>()),
]);
const SF: usize = header_terms([(1,size_of::<Manifest>()),(2,size_of::<OwnedExternalCharge>())]);
const HV: usize = HEADER_PREMISE_OPTION_BYTES;
const HD: usize = HEADER_DIRECTORY_OPTION_BYTES;
const HPI: usize = HEADER_PROBE_OPTION_BYTES;
const WL: [usize; 12] = original_source::HEADER_WORKLOAD_LAYOUT;
const WORKLOAD_P: usize = header_terms([
    (8,WL[0]),(8,WL[1]),(1,WL[9]),(17,WL[2]),(17,WL[3]),(7,WL[4]),(1,WL[10]),
    (19,WL[5]),(17,WL[7]),(20,WL[6]),(10,WL[11]),(6,WL[8]),(6,HJ),
]);
const WORKLOAD_S: usize = header_terms([
    (2,WL[0]),(2,WL[1]),(5,WL[2]),(5,WL[3]),(2,WL[4]),(5,WL[7]),(2,WL[8]),
    (5,WL[5]),(3,WL[11]),(6,WL[6]),(2,HJ),
]);

// Frozen outer table, one row per family in the reviewed section-6 census.
const ENTRY_P_ROWS: [usize; 15] = [
    header_terms([(2,GF),(4,HG),(4,HP),(5,HRP)]),
    header_terms([(6,HP),(18,HZ),(3,HG)]),
    header_terms([(96,HJ),(498,HB)]),
    WORKLOAD_P,
    header_terms([(16,HU),(6,HB),(20,HN),(16,HX),(14,HI),(6,HJ)]),
    header_terms([(7,HQ),(12,HN),(18,HZ),(4,HR),(3,HJ),(6,HS),(3,HE)]),
    header_terms([(5,GF),(5,SF),(4,HV),(4,HD),(8,HB),(checked_mul(12,TAU),HPI),(4,HH),(4,HT),(2,HO)]),
    header_terms([(8,HG),(14,HE),(16,HT),(8,HO)]),
    header_terms([(15,HO)]),
    header_terms([(3,AP),(4,AG)]),
    header_terms([(3,AO),(13,AT),(4,AE),(4,AG),(4,AH),(1,HT),(3,HJ),(2,HE)]),
    header_terms([(7,AG)]),
    header_terms([(7,AS)]),
    header_terms([(1,HR),(3,HJ),(6,AR),(4,AS),(4,AE),(2,HE)]),
    header_terms([(7,AH)]),
];
const ENTRY_S_ROWS: [usize; 15] = [
    header_terms([(1,HG),(1,HP),(2,HRP)]),
    header_terms([(2,HP),(6,HZ),(1,HG)]),
    header_terms([(102,HB)]),
    WORKLOAD_S,
    header_terms([(4,HU),(2,HB),(6,HN),(6,HX),(4,HI),(2,HJ)]),
    header_terms([(2,HQ),(4,HN),(6,HZ),(1,HR),(1,HJ),(2,HS),(1,HE)]),
    header_terms([(1,GF),(1,SF),(1,HH),(1,HV),(1,HD),(2,HB),(checked_mul(3,TAU),HPI),(1,HT),(1,HO)]),
    header_terms([(4,HT),(4,HO),(3,HE)]),
    header_terms([(5,HO)]),
    header_terms([(1,AP),(1,AG)]),
    header_terms([(1,AO),(4,AT),(1,AE),(1,AG),(1,AH),(1,HJ)]),
    header_terms([(2,AG)]),
    header_terms([(2,AS)]),
    header_terms([(1,HJ),(2,AR),(1,AS),(1,AE)]),
    header_terms([(2,AH)]),
];
const K_ENTRY: u64 = 24;
const V_ENTRY: u64 = checked_work(checked_add(2001, checked_mul(27, TAU)));
const P_ENTRY: usize = checked_sum(ENTRY_P_ROWS);
const S_ENTRY: usize = checked_sum(ENTRY_S_ROWS);
const S_TOTAL: usize = checked_add(S_ENTRY, HEADER_STAGE_S);
const P_TOTAL: usize = checked_add(P_ENTRY, HEADER_STAGE_P);
const K_TOTAL: u64 = header_add64(K_ENTRY, HEADER_STAGE_K);
const V_TOTAL: u64 = header_add64(V_ENTRY, HEADER_STAGE_V);
const W_TOTAL: u64 = header_add64(header_add64(K_TOTAL, V_TOTAL), checked_work(P_TOTAL));
const HEADER_EXTRA_BYTES: usize = checked_add(ENERGY_RAW_ENTRY_BYTES, S_TOTAL);
const HEADER_EXTRA_WORK: u64 = header_add64(ENERGY_RAW_ENTRY_WORK, W_TOTAL);

// Default destruction only. Logical adapter/control cells in the reviewed
// normalization retire BEFORE forwarding to unchanged owner boundaries. Rust
// field order keeps real payloads before guards/controller; no physical-stack
// instrumentation, duplicate destructor, late quote or deferred sponsorship.
impl HeaderPrepared {
    pub(in crate::replicated_decoder) fn prepare(
        experiment: &[u8], config: &[u8], rows: usize, outputs: usize,
    ) -> Result<Self, Error> {
        Self::prepare_impl(experiment, config, rows, outputs, false)
    }

    fn prepare_impl(
        experiment: &[u8], config: &[u8], rows: usize, outputs: usize,
        candidate_directory: bool,
    ) -> Result<Self, Error> {
        const EXTRA_BYTES: usize = HEADER_EXTRA_BYTES;
        const EXTRA_WORK: u64 = HEADER_EXTRA_WORK;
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

    header_payload_function! {
        fn stage(geometry:&GeometryOwner,rows:usize,outputs:usize,
            session:[u8;32],source:[u8;32],composition:[u8;32])->Result<RawHeaderStage,Error>;
        before {}
        owners((geometry.original),(geometry.experiment),(geometry.root));
        dimensions(rows,outputs); identities(session,source,composition);
        locals(schema,metadata,manifest_charge,bytes,params,activation,manifest,collection_charge);
        after {
            Ok(RawHeaderStage {manifest,manifest_charge,collection_charge})
        }
    }

    pub(in crate::replicated_decoder) fn begin_header(
        self, session: [u8;32], source: [u8;32], composition: [u8;32],
    ) -> EnergyHeaderOutcome {
        let Self { geometry } = self;
        if session==[0;32] || source==[0;32] || composition==[0;32] {
            return EnergyHeaderOutcome {
                state: EnergyHeaderState::Refused {error:Error::Binding,geometry},
            };
        }
        let workload=geometry.original.workload();
        let rows=match usize::try_from(workload.max_input_tokens) {
            Ok(value)=>value,
            Err(_)=>return EnergyHeaderOutcome {
                state:EnergyHeaderState::Refused {error:Error::Bounds,geometry},
            },
        };
        let outputs=match usize::try_from(workload.max_new_tokens) {
            Ok(value)=>value,
            Err(_)=>return EnergyHeaderOutcome {
                state:EnergyHeaderState::Refused {error:Error::Bounds,geometry},
            },
        };
        let stage=match Self::stage(&geometry,rows,outputs,session,source,composition) {
            Ok(stage)=>stage,
            Err(error)=>return EnergyHeaderOutcome {
                state:EnergyHeaderState::Refused {error,geometry},
            },
        };
        let GeometryOwner {original,experiment,limits,controller,root}=geometry;
        let RawHeaderStage {manifest,manifest_charge,collection_charge}=stage;
        let header=SourceHeaderEntry {
            #[cfg(test)] header_drop_probe:None,
            #[cfg(test)] collection_drop_probe:None,
            #[cfg(test)] collection_after_drop_probe:None,
            #[cfg(test)] retirement_manifest_before:append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_manifest_after:append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_collection_before:append_retirement_support::Sentinel::dormant(),
            #[cfg(test)] retirement_collection_after:append_retirement_support::Sentinel::dormant(),
            raw_premise:None,manifest,directory:None,original,experiment,limits,
            manifest_charge,collection_charge,controller,root,
            failed:false,candidate_directory:false,
        };
        EnergyHeaderOutcome {state:EnergyHeaderState::Ready {header}}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::original_import::test_support::{DropProbe, DropTrace, DropTraceState, ProbeKind};
    use std::sync::Mutex;

    // Local metadata recipe from source_geometry_tests; no sibling visibility
    // widened and no accepted owner, workload or allocation internals forged.
    const CONFIG: &[u8] = br#"{"model_type":"qwen2","hidden_size":2,"intermediate_size":2,"num_hidden_layers":1,"num_attention_heads":1,"num_key_value_heads":1,"vocab_size":3,"max_position_embeddings":16,"rms_norm_eps":0.000001,"hidden_act":"silu","tie_word_embeddings":false,"attention_bias":false,"rope_theta":10000.0}"#;
    const SCHEMA: &str = "pllm.replicated-decoder.manifest.v1";

    fn experiment_with_workload(storage: &str, inputs: usize, outputs: usize) -> Vec<u8> {
        serde_json::to_vec(&serde_json::json!({
            "schema": "pllm.experiment.v1", "name": "geometry-owner",
            "pipeline": {"model": {"source": "original-tiny-source"}, "components": {
                "linear": {"component": crate::replicated_decoder::sdk::PROTOCOL,
                    "params": {"weights": "public", "range_policy": "checked",
                        "max_abs_activation": 1, "storage": storage}}}},
            "deployment": {"kind": "local", "root": "."},
            "budget": {"requests": 1, "max_input_tokens": inputs, "max_new_tokens": outputs}
        })).unwrap()
    }
    fn experiment() -> Vec<u8> { experiment_with_workload("compact", 4, 2) }
    fn experiment_without_activation() -> Vec<u8> {
        let mut value: serde_json::Value = serde_json::from_slice(&experiment()).unwrap();
        value["pipeline"]["components"]["linear"]["params"].as_object_mut().unwrap()
            .remove("max_abs_activation").unwrap();
        serde_json::to_vec(&value).unwrap()
    }
    fn prepared() -> HeaderPrepared { HeaderPrepared::prepare(&experiment(), CONFIG, 4, 2).unwrap() }
    fn io_snapshot() -> (usize, usize, usize, [usize; 7]) {
        use crate::original_import::test_support::{WRITER_FACTORIES, READER_PROBES};
        (HEADER_FACTORIES.with(|n| n.get()),
         snapshot_directory::OwnedSnapshotDirectory::factories_for_tests(),
         WRITER_FACTORIES.with(|n| n.get()), READER_PROBES.with(|n| n.get()))
    }
    fn baseline() -> usize { OwnedBudget::resources().unwrap().initial_reserved_bytes }
    fn remaining(g: &GeometryOwner) -> u64 {
        g.limits.max_work.checked_sub(g.original.resources().prepaid_work).unwrap()
            .checked_sub(HEADER_EXTRA_WORK).unwrap()
    }
    fn metadata_work() -> u64 {
        let independent = u64::try_from(CONFIG.len().checked_add(1).unwrap()).unwrap();
        assert_eq!(config_copy_visits(CONFIG.len()).unwrap(), independent);
        independent
    }
    fn metadata_bytes() -> usize {
        size_of::<Manifest>().checked_add(SCHEMA.len()).unwrap().checked_add(CONFIG.len()).unwrap()
            .max(OriginalSourcePlan::compiler_metadata_control_bytes().unwrap())
    }

    // Inline wrappers are movable; nonempty raw backing stays stable across moves.
    // Pointers are compared only while owners live, never dereferenced. Expected
    // bytes/value copies retain no source owner, Arc or covering guard.
    struct ExperimentIdentity {
        raw: *const u8,
        bytes: Vec<u8>,
        value: serde_json::Value,
    }
    fn experiment_identity(e: &OwnedCharged<json::ImportedValue>) -> ExperimentIdentity {
        let p = e.payload();
        assert!(!p.raw().is_empty());
        ExperimentIdentity {raw:p.raw().as_ptr(),bytes:p.raw().to_vec(),value:p.value().clone()}
    }
    fn experiment_matches(e: &OwnedCharged<json::ImportedValue>, s: &ExperimentIdentity) -> bool {
        let p = e.payload();
        !p.raw().is_empty() && p.raw().as_ptr()==s.raw && p.raw().len()==s.bytes.len()
            && p.raw()==s.bytes.as_slice() && p.value()==&s.value
    }
    struct Identity {
        plan: *const pllm_models::DecoderPlan,
        config: *const u8,
        budget: *const pllm_garble::shared_allocation::Budget,
        experiment: ExperimentIdentity,
        experiment_budget: *const pllm_garble::shared_allocation::Budget,
        limits: original_source::Limits,
        payload: usize,
        charged: usize,
        peak: usize,
    }
    fn identity_snapshot(g: &GeometryOwner) -> Identity {
        Identity {
            plan:g.original.plan(), config:g.original.raw_configuration().as_ptr(),
            budget:g.original.budget(), experiment:experiment_identity(&g.experiment),
            experiment_budget:g.experiment.budget(), limits:g.limits,
            payload:g.controller.payload_bytes(), charged:g.controller.charged_bytes(),
            peak:g.root.budget().admitted_peak_bytes(),
        }
    }
    fn assert_geometry_retained(g: &GeometryOwner, snap: &Identity, used: usize) {
        assert!(std::ptr::eq(g.original.plan(), snap.plan));
        assert_eq!(g.original.raw_configuration().as_ptr(), snap.config);
        assert_eq!(g.original.raw_configuration(), CONFIG);
        assert!(std::ptr::eq(g.original.budget(), snap.budget));
        assert!(experiment_matches(&g.experiment,&snap.experiment));
        assert!(std::ptr::eq(g.experiment.budget(), snap.experiment_budget));
        assert!(std::ptr::eq(g.original.budget(), g.root.budget()));
        assert!(std::ptr::eq(g.experiment.budget(), g.root.budget()));
        assert!(g.controller.is_for(g.original.budget()));
        assert_limits(g.limits,snap.limits);
        assert_eq!(g.controller.payload_bytes(), snap.payload);
        assert_eq!(g.controller.charged_bytes(), snap.charged);
        assert_eq!(g.root.budget().used_bytes(), used);
        assert!(g.root.budget().admitted_peak_bytes() >= used);
        assert!(g.root.budget().admitted_peak_bytes() >= snap.peak);
    }
    fn assert_limits(a: original_source::Limits, b: original_source::Limits) {
        assert_eq!(a.max_work,b.max_work);
        assert_eq!(a.max_working_payload,b.max_working_payload);
        assert_eq!(a.expansion.max_layers,b.expansion.max_layers);
        assert_eq!(a.expansion.max_feature_width,b.expansion.max_feature_width);
        assert_eq!(a.expansion.max_attention_heads,b.expansion.max_attention_heads);
        assert_eq!(a.expansion.max_vocabulary,b.expansion.max_vocabulary);
        assert_eq!(a.expansion.max_tensor_elements,b.expansion.max_tensor_elements);
        assert_eq!(a.factory.max_operations_per_phase,b.factory.max_operations_per_phase);
        assert_eq!(a.factory.max_string_bytes,b.factory.max_string_bytes);
        assert_eq!(a.factory.max_attribute_nodes,b.factory.max_attribute_nodes);
        assert_eq!(a.factory.max_retained_strings,b.factory.max_retained_strings);
        assert_eq!(a.factory.max_factory_bytes,b.factory.max_factory_bytes);
    }
    fn refused(out: &EnergyHeaderOutcome, error: Error) -> &GeometryOwner {
        match &out.state {
            EnergyHeaderState::Refused {error: actual, geometry} => {
                assert_eq!(*actual, error); geometry
            }
            EnergyHeaderState::Ready {..} => panic!("expected terminal refusal"),
        }
    }
    fn ready(out: &EnergyHeaderOutcome) -> &SourceHeaderEntry {
        match &out.state {
            EnergyHeaderState::Ready {header} => header,
            EnergyHeaderState::Refused {error,..} => panic!("unexpected refusal: {error:?}"),
        }
    }
    fn check_manifest(h: &SourceHeaderEntry, rows: usize) {
        let m = &h.manifest;
        assert_eq!(m.schema, SCHEMA);
        assert_eq!(m.weights, WeightMode::Public);
        assert_eq!(m.execution.range_policy, RangePolicy::Checked);
        assert_eq!(m.execution.max_abs_activation, 1);
        assert_eq!(m.execution.lookup, LookupPolicy::PerToken);
        assert_eq!(m.execution.selection, SelectionPolicy::Expanded);
        assert_eq!(m.execution.peer_transport, PeerTransport::Http);
        assert_eq!(m.config, CONFIG);
        assert_eq!(m.config.capacity(), CONFIG.len());
        assert_ne!(m.config.as_ptr(), h.original.raw_configuration().as_ptr());
        assert_eq!((m.rows, m.outputs), (rows, 2));
        let workload = h.original.workload();
        assert_eq!(m.rows, usize::try_from(workload.max_input_tokens).unwrap());
        assert_eq!(m.outputs, usize::try_from(workload.max_new_tokens).unwrap());
        assert_eq!((m.session,m.source,m.composition), ([1;32],[2;32],[3;32]));
        assert!(m.tensors.is_empty() && m.norms.is_empty());
        assert_eq!(m.program, [0;32]);
        assert!(h.raw_premise.is_none() && h.directory.is_none());
        assert!(!h.failed && !h.candidate_directory);
        assert!(h.header_drop_probe.is_none() && h.collection_drop_probe.is_none()
            && h.collection_after_drop_probe.is_none());
        assert!(h.manifest_charge.is_for(h.root.budget()));
        assert!(h.collection_charge.is_for(h.root.budget()));
        assert_eq!(h.manifest_charge.payload_bytes(), metadata_bytes());
        assert_eq!(h.collection_charge.payload_bytes(), 0);
    }

    #[test]
    fn header_entry_actual_layout_and_canonical_types() {
        assert_eq!(size_of::<HeaderPrepared>(), size_of::<GeometryOwner>());
        assert_eq!(size_of::<Result<HeaderPrepared,Error>>(), size_of::<Result<GeometryOwner,Error>>());
        assert!(size_of::<usize>() <= size_of::<u64>());
        let _: fn(&[u8], &[u8], usize, usize) -> Result<HeaderPrepared,Error> = HeaderPrepared::prepare;
        let _: fn(HeaderPrepared,[u8;32],[u8;32],[u8;32]) -> EnergyHeaderOutcome = HeaderPrepared::begin_header;
        let _: fn(&GeometryOwner,usize,usize,[u8;32],[u8;32],[u8;32]) -> Result<RawHeaderStage,Error> = HeaderPrepared::stage;
        let e: pllm_core::puma::Error = Error::Bounds;
        let _: Error = e;
        assert_eq!(WL[0], size_of::<&OriginalSourcePlan>());
        assert_eq!(WL[8], size_of::<&'static str>());
        assert_eq!(WL[11], size_of::<DecoderWorkload>());
        assert_eq!(HS, size_of::<RawHeaderStage>());
        assert_eq!(HR, size_of::<Result<RawHeaderStage,pllm_core::puma::Error>>());
        assert_eq!(HV,size_of::<Option<super::super::super::super::raw_owner::TrustedRawPremise>>());
        assert_eq!(HD,size_of::<Option<Arc<snapshot_directory::OwnedSnapshotDirectory>>>());
        assert_eq!(HPI, size_of::<Option<crate::original_import::test_support::DropProbe>>());
        // Private Context/Configured: literal owner expressions reviewed, not
        // synthetic twins. No Stage/Header/Outcome layout equality assumed.
    }

    #[test]
    fn header_entry_legacy_defaults_and_v1_remain_unchanged() {
        let input = experiment();
        let ordinary = GeometryOwner::prepare(&input,CONFIG,4,2).unwrap();
        let raw = GeometryOwner::prepare_raw_entry(&input,CONFIG,4,2).unwrap();
        let candidate = GeometryOwner::prepare_candidate(&input,CONFIG,4,2).unwrap();
        let v1 = PreparedEnergyGeometry::prepare(&input,CONFIG,4,2).unwrap();
        let new = prepared();
        let floor = geometry_controller_floor().unwrap().checked_add(additional_controller_bytes().unwrap()).unwrap();
        assert_eq!(ordinary.controller.payload_bytes(), floor);
        assert_eq!(raw.controller.payload_bytes(), floor.checked_add(RAW_IMPORT_ENTRY_BYTES).unwrap());
        assert_eq!(candidate.controller.payload_bytes(), floor.checked_add(snapshot_directory::DIRECTORY_ENTRY_BYTES).unwrap());
        assert_eq!(v1.geometry.controller.payload_bytes(), floor.checked_add(ENERGY_RAW_ENTRY_BYTES).unwrap());
        assert_eq!(new.geometry.controller.payload_bytes(), v1.geometry.controller.payload_bytes().checked_add(S_TOTAL).unwrap());
        for g in [&raw,&candidate,&v1.geometry,&new.geometry] {
            assert_eq!(g.original.plan().digest(),ordinary.original.plan().digest());
            assert_eq!(g.original.raw_configuration(),CONFIG);
        }
        // Source compatibility, not a negative compilation proof.
        let ingress = include_str!("../../source_entry_ingress.rs");
        let definitions = ingress.lines().map(str::trim_start);
        assert_eq!(definitions.clone().filter(|line| line.starts_with("macro_rules! header_payload_function {")).count(),1);
        assert!(!definitions.clone().any(|line| line.starts_with("macro_rules! source_header_entry {")));
        assert!(ingress.contains("let directory=if true {None} else"));
        assert!(ingress.contains("let directory=if defer_directory {None} else"));
        let geometry = include_str!("../../source_geometry.rs");
        assert_eq!(geometry.matches("macro_rules! geometry_prepare_body").count(),1);
        assert!(geometry.contains("Self::prepare_with_entry::<0,0>(experiment, config, rows, outputs, false)"));
        assert!(geometry.contains("Self::prepare_with_entry::<0,0>(experiment, config, rows, outputs, true)"));
    }

    #[test]
    fn header_entry_first_refusals_preserve_legacy_errors_without_io() {
        let io = io_snapshot();
        let input = experiment();
        let expanded = experiment_with_workload("expanded",4,2);
        let oversized = vec![b'x'; (32<<10)+1];
        let big_config = vec![b'x'; source_policy::CONFIG_BYTES+1];
        let mut omitted: serde_json::Value = serde_json::from_slice(&input).unwrap();
        omitted["pipeline"]["components"]["linear"]["params"].as_object_mut().unwrap().remove("storage");
        let omitted = serde_json::to_vec(&omitted).unwrap();
        for (exp,config,rows,outputs) in [
            (&b""[..],CONFIG,4,2),(oversized.as_slice(),CONFIG,4,2),
            (input.as_slice(),&b""[..],4,2),(input.as_slice(),big_config.as_slice(),4,2),
            (&b"x"[..],CONFIG,4,2),(input.as_slice(),&b"x"[..],4,2),
            (expanded.as_slice(),CONFIG,4,2),(omitted.as_slice(),CONFIG,4,2),
            (input.as_slice(),CONFIG,4,1),(input.as_slice(),CONFIG,0,2),
            (input.as_slice(),CONFIG,32,2),(input.as_slice(),CONFIG,5,2),
        ] {
            let expected = GeometryOwner::prepare_raw_entry(exp,config,rows,outputs).err().unwrap();
            assert_eq!(HeaderPrepared::prepare(exp,config,rows,outputs).err().unwrap(),expected);
        }
        assert_eq!(io_snapshot(),io);
    }

    #[test]
    fn header_entry_shared_sponsor_refusal_skips_finish_without_io() {
        fn debit_refusal(reached: &mut bool) -> Result<GeometryOwner,Error> {
            let input = experiment();
            let experiment = input.as_slice(); let config = CONFIG;
            let rows = 4; let outputs = 2; let candidate = false;
            const BYTES: usize = HEADER_EXTRA_BYTES;
            const WORK: u64 = u64::MAX;
            geometry_prepare_body!(experiment,config,rows,outputs,candidate,BYTES,WORK,
                |original, imported, limits, controller, root| {
                    *reached = true;
                    Ok(GeometryOwner {original,experiment:imported,limits,controller,root})
                }
            )
        }
        let io = io_snapshot(); let mut reached = false;
        assert!(matches!(debit_refusal(&mut reached),Err(Error::Bounds)));
        assert!(!reached);
        assert_eq!(io_snapshot(),io);
        // Shared sponsor primitive, NOT fixed-constructor one-short injection.
    }

    #[test]
    fn header_entry_constructor_reserves_exact_controller_and_live_owners() {
        let io = io_snapshot();
        for one_short in [false,true] {
            let owner = prepared();
            let g = &owner.geometry;
            let observer = g.root.try_clone().unwrap();
            let snap = identity_snapshot(g); let used = observer.budget().used_bytes();
            let payload = geometry_controller_floor().unwrap().checked_add(additional_controller_bytes().unwrap()).unwrap()
                .checked_add(HEADER_EXTRA_BYTES).unwrap();
            assert_eq!(g.controller.payload_bytes(),payload);
            assert_eq!(g.controller.charged_bytes(),payload.checked_add(size_of::<OwnedExternalCharge>()).unwrap());
            assert_geometry_retained(g,&snap,used);
            let debit = g.original.prepay_compiler_metadata(&g.controller,remaining(g).checked_add(u64::from(one_short)).unwrap());
            if one_short { assert!(matches!(debit,Err(original_source::Error::Work))); }
            else {
                debit.unwrap();
                assert!(matches!(g.original.prepay_compiler_metadata(&g.controller,1),Err(original_source::Error::Work)));
            }
            assert!(matches!(g.original.prepay_compiler_metadata(&g.controller,0),Err(original_source::Error::Burned)));
            assert_geometry_retained(g,&snap,used);
            drop(owner); assert_eq!(observer.budget().used_bytes(),baseline());
        }
        assert_eq!(io_snapshot(),io);
    }

    #[test]
    fn header_entry_entry_fee_exact_one_short_on_genuine_original() {
        let io = io_snapshot();
        for short in [false,true] {
            let g = GeometryOwner::prepare_with_entry::<HEADER_EXTRA_BYTES,0>(&experiment(),CONFIG,4,2,false).unwrap();
            let observer = g.root.try_clone().unwrap();
            let used = observer.budget().used_bytes(); let snap = identity_snapshot(&g);
            let r = g.limits.max_work.checked_sub(g.original.resources().prepaid_work).unwrap();
            let before = r.checked_sub(HEADER_EXTRA_WORK).unwrap().checked_add(u64::from(short)).unwrap();
            g.original.prepay_compiler_metadata(&g.controller,before).unwrap();
            let debit = g.original.prepay_compiler_metadata(&g.controller,HEADER_EXTRA_WORK);
            if short { assert!(matches!(debit,Err(original_source::Error::Work))); }
            else {
                debit.unwrap();
                assert!(matches!(g.original.prepay_compiler_metadata(&g.controller,1),Err(original_source::Error::Work)));
            }
            assert!(matches!(g.original.prepay_compiler_metadata(&g.controller,0),Err(original_source::Error::Burned)));
            assert_geometry_retained(&g,&snap,used);
            drop(g); assert_eq!(observer.budget().used_bytes(),baseline());
        }
        assert_eq!(io_snapshot(),io);
        // Genuine Original debit boundaries only. No alternate branded issuer.
    }

    #[test]
    fn header_entry_controller_primitive_exact_one_short_release() {
        let c = geometry_controller_floor().unwrap().checked_add(additional_controller_bytes().unwrap()).unwrap()
            .checked_add(HEADER_EXTRA_BYTES).unwrap();
        let limit = baseline().checked_add(c).unwrap().checked_add(size_of::<OwnedExternalCharge>()).unwrap();
        let exact = OwnedBudget::new(limit).unwrap();
        let charge = exact.charge_external(c).unwrap();
        assert!(charge.is_for(exact.budget()));
        assert_eq!(charge.payload_bytes(),c); assert_eq!(exact.budget().used_bytes(),limit);
        drop(charge); assert_eq!(exact.budget().used_bytes(),baseline());
        let short = OwnedBudget::new(limit.checked_sub(1).unwrap()).unwrap();
        assert!(short.charge_external(c).is_err());
        assert_eq!(short.budget().used_bytes(),baseline());
    }

    #[test]
    fn header_entry_workload_arity_and_context_capacity_refuse_before_brand() {
        let io = io_snapshot(); let input = experiment();
        let mut config: serde_json::Value = serde_json::from_slice(CONFIG).unwrap();
        config["max_position_embeddings"] = 1.into();
        let config = serde_json::to_vec(&config).unwrap();
        for (rows,outputs,cfg) in [(4,1,CONFIG),(4,0,CONFIG),(0,2,CONFIG),(5,2,CONFIG),(4,2,config.as_slice())] {
            let error = GeometryOwner::prepare_raw_entry(&input,cfg,rows,outputs).err().unwrap();
            assert_eq!(HeaderPrepared::prepare(&input,cfg,rows,outputs).err().unwrap(),error);
        }
        for rows in [4,3] {
            let owner = HeaderPrepared::prepare(&input,CONFIG,rows,2).unwrap();
            let out = owner.begin_header([1;32],[2;32],[3;32]); check_manifest(ready(&out),rows);
        }
        assert_eq!(io_snapshot(),io);
    }

    #[test]
    fn header_entry_three_identity_refusals_retain_exact_geometry() {
        let io = io_snapshot();
        {
            let a = prepared(); let b = prepared();
            let snap = identity_snapshot(&a.geometry);
            assert_eq!(a.geometry.experiment.payload().raw(),b.geometry.experiment.payload().raw());
            assert_eq!(a.geometry.experiment.payload().value(),b.geometry.experiment.payload().value());
            assert_eq!(a.geometry.original.raw_configuration(),b.geometry.original.raw_configuration());
            assert_eq!(a.geometry.original.plan().digest(),b.geometry.original.plan().digest());
            assert!(experiment_matches(&a.geometry.experiment,&snap.experiment));
            assert!(!experiment_matches(&b.geometry.experiment,&snap.experiment));
            assert_ne!(a.geometry.experiment.payload().raw().as_ptr(),b.geometry.experiment.payload().raw().as_ptr());
            assert_ne!(a.geometry.original.raw_configuration().as_ptr(),b.geometry.original.raw_configuration().as_ptr());
            assert!(!std::ptr::eq(a.geometry.original.plan(),b.geometry.original.plan()));
            assert!(!std::ptr::eq(a.geometry.root.budget(),b.geometry.root.budget()));
        }
        {
            let root = OwnedBudget::new(MAX_ALLOCATION_BYTES).unwrap();
            let input = experiment();
            let a = import_json(&root,&input).unwrap();
            let b = import_json(&root,&input).unwrap();
            let snap = experiment_identity(&a);
            assert_eq!(a.payload().raw(),b.payload().raw());
            assert_eq!(a.payload().value(),b.payload().value());
            assert!(std::ptr::eq(a.budget(),root.budget()));
            assert!(std::ptr::eq(b.budget(),root.budget()));
            assert!(std::ptr::eq(a.payload().raw_owner().budget(),root.budget()));
            assert!(std::ptr::eq(b.payload().raw_owner().budget(),root.budget()));
            assert_ne!(a.payload().raw().as_ptr(),b.payload().raw().as_ptr());
            assert!(experiment_matches(&a,&snap));
            assert!(!experiment_matches(&b,&snap));
            drop(snap); drop(b); drop(a);
            assert_eq!(root.budget().used_bytes(),baseline());
        }
        for (session,source,composition) in [([0;32],[2;32],[3;32]),([1;32],[0;32],[3;32]),([1;32],[2;32],[0;32])] {
            let owner = prepared(); let observer = owner.geometry.root.try_clone().unwrap();
            let used = observer.budget().used_bytes(); let snap = identity_snapshot(&owner.geometry);
            let out = owner.begin_header(session,source,composition);
            let g = refused(&out,Error::Binding); assert_geometry_retained(g,&snap,used);
            g.original.prepay_compiler_metadata(&g.controller,0).unwrap();
            drop(out); assert_eq!(observer.budget().used_bytes(),baseline());
        }
        assert_eq!(io_snapshot(),io);
    }

    #[test]
    fn header_entry_admission_and_reachable_stage_refusals() {
        let io = io_snapshot(); let input = experiment_without_activation();
        assert!(matches!(HeaderPrepared::prepare(&input,CONFIG,4,2),Err(Error::Binding)));
        assert!(matches!(GeometryOwner::prepare_raw_entry(&input,CONFIG,4,2),Err(Error::Binding)));
        assert_eq!(io_snapshot(),io);
        // Missing activation is constructor rejection, not a retained Stage fault.
        let owner = prepared();
        let observer = owner.geometry.root.try_clone().unwrap();
        let used = observer.budget().used_bytes(); let snap = identity_snapshot(&owner.geometry);
        let r = remaining(&owner.geometry);
        let m = metadata_work();
        owner.geometry.original.prepay_compiler_metadata(&owner.geometry.controller,
            r.checked_sub(m).unwrap().checked_add(1).unwrap()).unwrap();
        let out = owner.begin_header([1;32],[2;32],[3;32]);
        let g = refused(&out,Error::Bounds); assert_geometry_retained(g,&snap,used);
        assert!(matches!(g.original.prepay_compiler_metadata(&g.controller,0),Err(original_source::Error::Burned)));
        assert!(matches!(g.original.prepay_compiler_metadata(&g.controller,1),Err(original_source::Error::Burned)));
        drop(out); assert_eq!(observer.budget().used_bytes(),baseline()); assert_eq!(io_snapshot(),io);
    }

    #[test]
    fn header_entry_stage_metadata_work_exact_one_short_retains_geometry() {
        let io = io_snapshot();
        for short in [false,true] {
            let owner = prepared(); let g = &owner.geometry;
            let observer = g.root.try_clone().unwrap(); let used = observer.budget().used_bytes();
            let snap = identity_snapshot(g);
            let before = remaining(g).checked_sub(metadata_work()).unwrap().checked_add(u64::from(short)).unwrap();
            g.original.prepay_compiler_metadata(&g.controller,before).unwrap();
            let out = owner.begin_header([1;32],[2;32],[3;32]);
            if short {
                let g = refused(&out,Error::Bounds); assert_geometry_retained(g,&snap,used);
                assert!(matches!(g.original.prepay_compiler_metadata(&g.controller,0),Err(original_source::Error::Burned)));
            } else {
                let h = ready(&out); check_manifest(h,4);
                assert_eq!(h.root.budget().used_bytes(),used.checked_add(metadata_bytes()).unwrap()
                    .checked_add(size_of::<OwnedExternalCharge>().checked_mul(2).unwrap()).unwrap());
                assert!(matches!(h.original.prepay_compiler_metadata(&h.controller,1),Err(original_source::Error::Work)));
            }
            drop(out); assert_eq!(observer.budget().used_bytes(),baseline());
        }
        assert_eq!(io_snapshot(),io);
    }

    #[test]
    fn header_entry_stage_storage_boundaries_retain_original_controller() {
        assert_eq!(MAX_ALLOCATION_BYTES,MAX_PROGRAM_BYTES);
        let io = io_snapshot(); let q = size_of::<OwnedExternalCharge>(); let m = metadata_bytes();
        let heads = [q.checked_sub(1).unwrap(),q.checked_add(m).unwrap().checked_sub(1).unwrap(),
            q.checked_add(m).unwrap().checked_add(q).unwrap().checked_sub(1).unwrap(),
            q.checked_add(m).unwrap().checked_add(q).unwrap()];
        for (case,h) in heads.into_iter().enumerate() {
            let owner = prepared(); let g = &owner.geometry;
            let observer = g.root.try_clone().unwrap(); let used = observer.budget().used_bytes();
            let snap = identity_snapshot(g); let r = remaining(g);
            let blocker = g.root.charge_external(MAX_ALLOCATION_BYTES.checked_sub(used).unwrap()
                .checked_sub(q).unwrap().checked_sub(h).unwrap()).unwrap();
            let blocked = MAX_ALLOCATION_BYTES.checked_sub(h).unwrap();
            assert_eq!(observer.budget().used_bytes(),blocked);
            let out = owner.begin_header([1;32],[2;32],[3;32]);
            if case < 3 {
                let g = refused(&out,Error::Bounds); assert_geometry_retained(g,&snap,blocked);
                let spent = if case == 2 { metadata_work() } else { 0 };
                g.original.prepay_compiler_metadata(&g.controller,r.checked_sub(spent).unwrap()).unwrap();
                assert!(matches!(g.original.prepay_compiler_metadata(&g.controller,1),Err(original_source::Error::Work)));
            } else {
                let header = ready(&out); check_manifest(header,4);
                assert_eq!(observer.budget().used_bytes(),MAX_ALLOCATION_BYTES);
                assert_eq!(header.controller.charged_bytes(),snap.charged);
                assert!(std::ptr::eq(header.original.plan(),snap.plan));
                assert_eq!(header.manifest_charge.charged_bytes(),m.checked_add(q).unwrap());
                assert_eq!(header.collection_charge.charged_bytes(),q);
                header.original.prepay_compiler_metadata(&header.controller,r.checked_sub(metadata_work()).unwrap()).unwrap();
                assert!(matches!(header.original.prepay_compiler_metadata(&header.controller,1),Err(original_source::Error::Work)));
            }
            drop(out); drop(blocker); assert_eq!(observer.budget().used_bytes(),baseline());
        }
        assert_eq!(io_snapshot(),io);
    }

    #[test]
    fn header_entry_ready_preserves_original_fields_and_workload() {
        for rows in [4,3] {
            let io = io_snapshot();
            let owner = HeaderPrepared::prepare(&experiment(),CONFIG,rows,2).unwrap();
            let observer = owner.geometry.root.try_clone().unwrap();
            let snap = identity_snapshot(&owner.geometry); let used = observer.budget().used_bytes();
            let out = owner.begin_header([1;32],[2;32],[3;32]); let h = ready(&out);
            check_manifest(h,rows);
            assert!(std::ptr::eq(h.original.plan(),snap.plan));
            assert_eq!(h.original.raw_configuration().as_ptr(),snap.config);
            assert!(std::ptr::eq(h.original.budget(),snap.budget));
            assert!(experiment_matches(&h.experiment,&snap.experiment));
            assert!(std::ptr::eq(h.experiment.budget(),snap.experiment_budget));
            assert!(std::ptr::eq(h.root.budget(),snap.budget));
            assert_limits(h.limits,snap.limits);
            assert_eq!(h.controller.payload_bytes(),snap.payload);
            assert_eq!(h.controller.charged_bytes(),snap.charged);
            assert!(h.controller.is_for(h.original.budget()));
            assert_eq!(observer.budget().used_bytes(),used.checked_add(metadata_bytes()).unwrap()
                .checked_add(size_of::<OwnedExternalCharge>().checked_mul(2).unwrap()).unwrap());
            assert_eq!(io_snapshot(),io);
            // Legacy comparison has its OWN expected factory delta.
            let legacy_before = io_snapshot();
            let legacy = SourceHeaderEntry::begin_raw_entry(&experiment(),CONFIG,rows,2,[1;32],[2;32],[3;32]).unwrap();
            assert_eq!(serde_json::to_value(&h.manifest).unwrap(),serde_json::to_value(&legacy.manifest).unwrap());
            assert_eq!(io_snapshot(),(legacy_before.0+1,legacy_before.1,legacy_before.2,legacy_before.3));
            drop(legacy); drop(out); assert_eq!(observer.budget().used_bytes(),baseline());
        }
    }

    #[test]
    fn header_entry_default_drop_releases_prepared_ready_and_refused() {
        let io = io_snapshot();
        for case in 0..4 {
            let owner = prepared();
            let observer = owner.geometry.root.try_clone().unwrap();
            assert!(observer.budget().used_bytes() > baseline());
            if case == 0 { drop(owner); }
            else {
                if case == 2 {
                    let g = &owner.geometry;
                    let before = remaining(g).checked_sub(metadata_work()).unwrap().checked_add(1).unwrap();
                    g.original.prepay_compiler_metadata(&g.controller,before).unwrap();
                }
                let out = owner.begin_header(if case == 1 {[0;32]} else {[1;32]},[2;32],[3;32]);
                if case == 3 { check_manifest(ready(&out),4); }
                else if case == 2 { refused(&out,Error::Bounds); }
                else { refused(&out,Error::Binding); }
                drop(out);
            }
            assert_eq!(observer.budget().used_bytes(),baseline());
        }
        assert_eq!(io_snapshot(),io);
    }

    #[test]
    fn header_entry_ready_existing_guard_probes_retire_in_field_order() {
        let io = io_snapshot(); let owner = prepared();
        let observer = owner.geometry.root.try_clone().unwrap();
        let mut out = owner.begin_header([1;32],[2;32],[3;32]);
        let trace = Arc::new(DropTrace {
            counter: observer.try_clone().unwrap(),
            state: Mutex::new(DropTraceState {
                next:0,covering_lease_live:true,header_live:true,payload:None,
                lease_retiring_at:None,header_retiring_at:None,before_guard_used:None,
                at_header_used:None,after_guard_used:None,lease_retired_at:None,
            }),
        });
        let (collection,controller) = match &mut out.state {
            EnergyHeaderState::Ready {header} => {
                header.header_drop_probe=Some(DropProbe {trace:Arc::clone(&trace),kind:ProbeKind::Header});
                header.collection_drop_probe=Some(DropProbe {trace:Arc::clone(&trace),kind:ProbeKind::CoveringLease});
                header.collection_after_drop_probe=Some(DropProbe {trace:Arc::clone(&trace),kind:ProbeKind::AfterCoveringLease});
                (header.collection_charge.charged_bytes(),header.controller.charged_bytes())
            }
            _ => panic!("expected Ready"),
        };
        drop(out); let s = trace.snapshot();
        assert!(s.header_retiring_at.unwrap() < s.lease_retiring_at.unwrap());
        assert!(s.lease_retiring_at.unwrap() < s.lease_retired_at.unwrap());
        assert_eq!(s.before_guard_used.unwrap().checked_sub(s.after_guard_used.unwrap()).unwrap(),collection);
        assert_eq!(s.after_guard_used.unwrap(),baseline()
            .checked_add(size_of::<OwnedBudget>().checked_mul(2).unwrap()).unwrap()
            .checked_add(controller).unwrap());
        assert!(s.payload.is_none());
        assert_eq!(observer.budget().used_bytes(),baseline().checked_add(size_of::<OwnedBudget>()).unwrap());
        drop(trace);
        assert_eq!(observer.budget().used_bytes(),baseline());
        assert_eq!(io_snapshot(),io);
    }

    #[test]
    #[cfg(panic = "unwind")]
    fn header_entry_supported_unwind_releases_whole_terminal_owner() {
        let io = io_snapshot();
        for case in 0..3 {
            let owner = prepared(); let observer = owner.geometry.root.try_clone().unwrap();
            let result = if case == 0 {
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                    let _owned = owner; panic!("prepared synchronous unwind");
                }))
            } else {
                let outcome = owner.begin_header(if case == 1 {[1;32]} else {[0;32]},[2;32],[3;32]);
                if case == 1 { check_manifest(ready(&outcome),4); }
                else { refused(&outcome,Error::Binding); }
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                    let _owned = outcome; panic!("terminal synchronous unwind");
                }))
            };
            assert!(result.is_err()); assert_eq!(observer.budget().used_bytes(),baseline());
        }
        assert_eq!(io_snapshot(),io);
    }

    #[test]
    fn header_entry_stage_result_cancellation_keeps_geometry_live() {
        let io = io_snapshot();
        for unwind in [false,true] {
            let owner = prepared(); let g = &owner.geometry;
            let observer = g.root.try_clone().unwrap(); let used = observer.budget().used_bytes();
            let snap = identity_snapshot(g); let workload = g.original.workload();
            let result = HeaderPrepared::stage(g,usize::try_from(workload.max_input_tokens).unwrap(),
                usize::try_from(workload.max_new_tokens).unwrap(),[1;32],[2;32],[3;32]);
            let stage = result.as_ref().ok().unwrap();
            assert_eq!(stage.manifest.config,CONFIG);
            assert!(stage.manifest_charge.is_for(g.root.budget()));
            assert!(stage.collection_charge.is_for(g.root.budget()));
            assert_eq!(observer.budget().used_bytes(),used.checked_add(metadata_bytes()).unwrap()
                .checked_add(size_of::<OwnedExternalCharge>().checked_mul(2).unwrap()).unwrap());
            if unwind {
                #[cfg(panic = "unwind")]
                {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
                        let _stage = result.ok().unwrap(); panic!("Stage local synchronous unwind");
                    }));
                    assert!(result.is_err());
                }
                #[cfg(not(panic = "unwind"))]
                drop(result);
            } else { drop(result); }
            assert_geometry_retained(g,&snap,used);
            drop(owner); assert_eq!(observer.budget().used_bytes(),baseline());
            // No begin_header after this private borrowed cancellation fixture.
        }
        assert_eq!(io_snapshot(),io);
    }

    // Independent logical-event oracle. Each event has its site, operation,
    // typed traffic and fresh-slot bytes. No production polynomial/row arrays
    // initialize this inventory; endpoint and expression families expand below.
    #[derive(Default)]
    struct Oracle {
        k: u64, v: u64, p: usize, s: usize,
        events: Vec<(String, &'static str, usize, usize)>,
    }
    impl Oracle {
        fn event(&mut self, site: &str, op: &'static str, traffic: usize, slot: usize) {
            self.v = self.v.checked_add(1).unwrap();
            self.p = self.p.checked_add(traffic).unwrap();
            self.s = self.s.checked_add(slot).unwrap();
            self.events.push((site.to_owned(),op,traffic,slot));
        }
        fn ops(&mut self, site: &str, ops: &[&'static str]) {
            for op in ops { self.event(site,op,0,0); }
        }
        fn helper(&mut self) { self.k = self.k.checked_add(1).unwrap(); }
        fn cell(&mut self, site: &str, t: usize) {
            self.event(site,"Live",0,t);
            for op in ["Write","Read","Dead"] { self.event(site,op,t,0); }
        }
        fn field_write(&mut self, site: &str, t: usize) {
            self.event(site,"Project",0,0); self.event(site,"Write",t,0);
        }
        fn field_read(&mut self, site: &str, t: usize) {
            self.event(site,"Project",0,0); self.event(site,"Read",t,0);
        }
        fn tag(&mut self, site: &str, t: usize) {
            self.ops(site,&["Project"]); self.event(site,"Read",t,0); self.ops(site,&["Switch"]);
        }
        fn call(&mut self, site: &str, args: &[usize], result: usize, receive: bool) {
            for (i,t) in args.iter().enumerate() {
                self.cell(&format!("{site}.arg.{i}"),*t);
                self.cell(&format!("{site}.formal.{i}"),*t);
            }
            self.cell(&format!("{site}.tx"),result);
            if receive { self.cell(&format!("{site}.rx"),result); }
            self.ops(site,&["Return"]); self.helper();
        }
        fn try_site<T>(&mut self, site: &str) {
            use std::{convert::Infallible,ops::ControlFlow};
            let (t,re,e,x,c,z) = (size_of::<T>(),size_of::<Result<T,Error>>(),size_of::<Error>(),
                size_of::<Result<Infallible,Error>>(),size_of::<ControlFlow<Result<Infallible,Error>,T>>(),
                size_of::<Result<RawHeaderStage,Error>>());
            for name in ["input.rx","branch.arg","branch.formal"] { self.cell(&format!("{site}.{name}"),re); }
            for name in ["branch.ok.pattern","continue.pattern"] { self.cell(&format!("{site}.{name}"),t); }
            for name in ["branch.err.pattern","from_residual.err.pattern","identity.arg","identity.formal","identity.tx","identity.rx"] {
                self.cell(&format!("{site}.{name}"),e);
            }
            for name in ["branch.residual","break.pattern","from_residual.arg","from_residual.formal"] { self.cell(&format!("{site}.{name}"),x); }
            for name in ["branch.tx","branch.rx"] { self.cell(&format!("{site}.{name}"),c); }
            for name in ["from_residual.tx","from_residual.rx","stage.outgoing.tx"] { self.cell(&format!("{site}.{name}"),z); }
            for (name,ty) in [("branch.formal",re),("branch.rx",c),("from_residual.formal",x)] { self.tag(&format!("{site}.{name}"),ty); }
            self.ops(site,&["ConstructTag.ErrResidual","ConstructTag.Continue","ConstructTag.Break","ConstructTag.ErrOutgoing"]);
            for ty in [e,t,x,e] { self.field_write(site,ty); }
            for ty in [t,e,t,x,e] { self.field_read(site,ty); }
            self.ops(site,&["Return.branch","Return.identity","Return.from_residual","Return.stage",
                "Goto.branch.ok","Goto.branch.err","Join.branch","Goto.continue","Join.continue"]);
            for _ in 0..3 { self.helper(); }
        }
        fn map<T,F>(&mut self, site: &str) {
            let (t,f,e) = (size_of::<T>(),size_of::<F>(),size_of::<Error>());
            self.call(site,&[size_of::<Result<T,F>>(),0],size_of::<Result<T,Error>>(),false);
            self.call(&format!("{site}.closure"),&[0,f],e,true);
            for (name,ty) in [("ok.pattern",t),("err.pattern",f),("closure.value",0)] { self.cell(&format!("{site}.{name}"),ty); }
            self.tag(site,size_of::<Result<T,F>>());
            for ty in [t,f] { self.field_read(site,ty); }
            self.ops(site,&["ConstructTag.Ok","ConstructTag.Err"]);
            for ty in [t,e] { self.field_write(site,ty); }
            self.ops(site,&["Immediate.error","ConstructTag.error","Immediate.closure"]);
        }
        fn transfer(&mut self, site: &str, t: usize) { self.cell(site,t); }
        fn formal(&mut self, site: &str, t: usize) {
            self.transfer(&format!("{site}.arg"),t); self.transfer(&format!("{site}.formal"),t);
        }
        fn returned(&mut self, site: &str, t: usize) {
            for name in ["tx","rx","named"] { self.transfer(&format!("{site}.{name}"),t); }
            self.ops(site,&["Return"]);
        }
        fn construct(&mut self, site: &str, t: usize, fields: &[usize]) {
            self.event(site,"Live",0,t); self.ops(site,&["ConstructTag.budget"]);
            self.event(site,"Write",t,0); self.event(site,"Dead",t,0);
            for field in fields { self.field_read(site,*field); self.field_write(site,*field); }
        }
        fn immediate(&mut self, site: &str, t: usize) {
            self.event(site,"Live",0,t); self.ops(site,&["Immediate","ConstructTag.budget"]);
            self.event(site,"Write",t,0); self.event(site,"Dead",t,0);
        }
        fn dispatch(&mut self, site: &str, t: usize) {
            let j = size_of::<u8>();
            self.event(site,"Live.tag",0,j); self.ops(site,&["Project.tag"]);
            self.event(site,"Read.enum",t,0); self.ops(site,&["InspectTag"]);
            self.event(site,"Write.tag",j,0); self.event(site,"Read.tag",j,0);
            self.ops(site,&["Switch"]); self.event(site,"Dead.tag",j,0);
        }
        fn outward(&mut self, site: &str, t: usize) {
            self.event(site,"Read.tx",t,0); self.ops(site,&["Return"]);
            self.event(site,"Live.rx",0,t); self.event(site,"Write.rx",t,0); self.event(site,"Dead.rx",t,0);
        }
        fn forward(&mut self, site: &str, a: usize, b: usize) {
            self.cell(&format!("{site}.borrow"),a); self.cell(&format!("{site}.field.bridge"),b);
            self.ops(site,&["Project"]); self.event(site,"Write.old.argument",b,0);
            // New logical cells above retire before this unchanged boundary.
            self.ops(site,&["Boundary.old","Return.unit"]); self.helper();
        }
    }

    fn stage_oracle() -> Oracle {
        use pllm_garble::shared_allocation::Error as NativeError;
        use std::{collections::TryReserveError,num::TryFromIntError};
        let mut o = Oracle::default();
        let (u,v,w,b,d,e,q,m,g,z) = (size_of::<usize>(),size_of::<u64>(),size_of::<u32>(),size_of::<bool>(),
            size_of::<[u8;32]>(),size_of::<Error>(),size_of::<OwnedExternalCharge>(),size_of::<Manifest>(),
            size_of::<RawHeaderStage>(),size_of::<Result<RawHeaderStage,Error>>());
        let (h,i,j,original,geometry,root) = (size_of::<&str>(),size_of::<&[u8]>(),size_of::<&serde_json::Value>(),
            size_of::<&OriginalSourcePlan>(),size_of::<&GeometryOwner>(),size_of::<&OwnedBudget>());
        let (vec,string,policy) = (size_of::<Vec<u8>>(),size_of::<String>(),size_of::<ExecutionPolicy>());
        let (rp,lp,sp,pp) = (size_of::<RangePolicy>(),size_of::<LookupPolicy>(),size_of::<SelectionPolicy>(),size_of::<PeerTransport>());
        let (mt,mn) = (size_of::<BTreeMap<String,SourceTensor>>(),size_of::<crate::replicated_decoder::SourceNorms>());
        let (rn,ra) = (size_of::<Result<OwnedExternalCharge,NativeError>>(),size_of::<Result<(),TryReserveError>>());
        // Exactly 32 ordinary applications / 42 receiver+argument positions.
        let calls: Vec<(&str,Vec<usize>,usize,bool)> = vec![
            ("raw.meta",vec![original],i,true),("raw.visits",vec![original],i,true),
            ("raw.reserve",vec![original],i,true),("raw.capacity",vec![original],i,true),("raw.extend",vec![original],i,true),
            ("schema.len",vec![h],u,true),
            ("len.meta",vec![i],u,true),("len.visits",vec![i],u,true),("len.reserve",vec![i],u,true),("len.capacity",vec![i],u,true),
            ("plus.inner",vec![u,u],size_of::<Result<usize,Error>>(),false),
            ("plus.outer",vec![u,u],size_of::<Result<usize,Error>>(),false),
            ("charge.manifest",vec![root,u],rn,true),("charge.collection",vec![root,u],rn,true),
            ("visits",vec![u],size_of::<Result<u64,Error>>(),false),
            ("resize",vec![original,size_of::<&mut OwnedExternalCharge>(),u,v],size_of::<Result<(),Error>>(),false),
            ("bytes.new",vec![],vec,true),
            ("bytes.reserve",vec![size_of::<&mut Vec<u8>>(),u],ra,true),
            ("bytes.capacity",vec![size_of::<&Vec<u8>>()],u,true),
            ("bytes.extend",vec![size_of::<&mut Vec<u8>>(),i],size_of::<()>(),true),
            ("experiment.payload",vec![size_of::<&OwnedCharged<json::ImportedValue>>()],size_of::<&json::ImportedValue>(),true),
            ("experiment.value",vec![size_of::<&json::ImportedValue>()],j,true),
            ("index.pipeline",vec![j,h],j,true),("index.components",vec![j,h],j,true),
            ("index.linear",vec![j,h],j,true),("index.params",vec![j,h],j,true),("index.activation",vec![j,h],j,true),
            ("activation.as_u64",vec![j],size_of::<Option<u64>>(),true),
            ("schema.into",vec![h],string,true),("execution.default",vec![],policy,true),
            ("tensors.new",vec![],mt,true),("norms.new",vec![],mn,true),
        ];
        assert_eq!(calls.len(),32);
        assert_eq!(calls.iter().map(|c|c.1.len()).sum::<usize>(),42);
        assert_eq!(calls.iter().filter(|c|c.3).count(),28);
        for (site,args,result,receive) in calls { o.call(&format!("stage.call.{site}"),&args,result,receive); }
        o.map::<OwnedExternalCharge,NativeError>("stage.map.manifest");
        o.map::<(),TryReserveError>("stage.map.reserve");
        o.map::<OwnedExternalCharge,NativeError>("stage.map.collection");
        let (o64,o32,rj) = (size_of::<Option<u64>>(),size_of::<Option<u32>>(),size_of::<Result<u32,TryFromIntError>>());
        o.call("stage.activation.and_then",&[o64,0],o32,true);
        o.call("stage.activation.closure",&[0,v],o32,true);
        o.call("stage.activation.try_from",&[v],rj,true);
        o.call("stage.activation.ok",&[rj],o32,true);
        for (name,ty) in [("some.pattern",v),("ok.pattern",w),("err.pattern",size_of::<TryFromIntError>()),("closure.value",0)] {
            o.cell(&format!("stage.activation.{name}"),ty);
        }
        o.tag("stage.and_then.input",o64); o.tag("stage.ok.input",rj);
        for ty in [v,w,size_of::<TryFromIntError>()] { o.field_read("stage.activation.extract",ty); }
        o.ops("stage.activation.tags",&["ConstructTag.None.and_then","ConstructTag.Some.ok","ConstructTag.None.ok"]);
        o.field_write("stage.ok.some",w);
        for site in ["stage.and_then.control","stage.ok.control"] { o.ops(site,&["Goto.some","Goto.none","Join"]); }
        o.ops("stage.activation.closure.value",&["Immediate"]);
        o.call("stage.activation.ok_or",&[o32,e],size_of::<Result<u32,Error>>(),false);
        o.cell("stage.ok_or.some.pattern",w); o.tag("stage.ok_or.option",o32);
        o.field_read("stage.ok_or.extract",w);
        o.ops("stage.ok_or.tags",&["ConstructTag.Ok","ConstructTag.Err"]);
        for ty in [w,e] { o.field_write("stage.ok_or.fields",ty); }
        o.ops("stage.ok_or.control",&["Goto.some","Goto.none","Join","Immediate.Binding","ConstructTag.Binding"]);
        // Four genuine syntactically noncapturing closure environments, not fn pointers.
        assert_eq!(std::mem::size_of_val(&(|_: NativeError| Error::Bounds)),0);
        assert_eq!(std::mem::size_of_val(&(|_: TryReserveError| Error::Allocation)),0);
        assert_eq!(std::mem::size_of_val(&(|n: u64| u32::try_from(n).ok())),0);
        assert_eq!(std::mem::size_of_val(&(|_: NativeError| Error::Bounds)),0);
        o.try_site::<usize>("stage.try.01.inner_plus");
        o.try_site::<usize>("stage.try.02.outer_plus");
        o.try_site::<OwnedExternalCharge>("stage.try.03.manifest_charge");
        o.try_site::<u64>("stage.try.04.visits");
        o.try_site::<()>("stage.try.05.resize");
        o.try_site::<()>("stage.try.06.reserve");
        o.try_site::<u32>("stage.try.07.activation");
        o.try_site::<OwnedExternalCharge>("stage.try.08.collection_charge");
        for (name,ty) in [("geometry",geometry),("rows",u),("outputs",u),("session",d),("source",d),("composition",d)] {
            o.cell(&format!("stage.formal.{name}"),ty);
        }
        for (name,ty) in [("schema",h),("metadata",u),("manifest_charge",q),("bytes",vec),("params",j),("activation",w),("manifest",m),("collection_charge",q)] {
            o.cell(&format!("stage.local.{name}"),ty);
        }
        for index in 0..9 {
            let site = format!("stage.geometry.place.{index}");
            if index != 0 { o.event(&site,"Read.repeat",geometry,0); }
            o.ops(&site,&["Project","Borrow"]);
        }
        o.event("stage.schema.into.repeat","Read",h,0);
        for site in ["stage.bytes.reserve.borrow","stage.bytes.capacity.borrow","stage.bytes.extend.borrow"] {
            o.event(site,"Read",vec,0); o.ops(site,&["Borrow"]);
        }
        o.event("stage.manifest_charge.resize.borrow","Read",q,0); o.ops("stage.manifest_charge.resize.borrow",&["Borrow"]);
        o.ops("stage.params.borrow",&["Borrow"]);
        for site in ["schema.literal","manifest.size","charge.manifest.zero","charge.collection.zero",
            "key.pipeline","key.components","key.linear","key.params","key.activation","program.zero"] {
            o.ops(&format!("stage.init.{site}"),&["Immediate"]);
        }
        for site in ["stage.init.Public","stage.init.Checked"] { o.ops(site,&["Immediate","ConstructTag"]); }
        for (site,ty,is_enum) in [("range",rp,true),("activation",w,false),("lookup",lp,true),("selection",sp,true),("transport",pp,true)] {
            let site = format!("stage.default.{site}"); o.ops(&site,&["Immediate"]);
            if is_enum { o.ops(&site,&["ConstructTag"]); } o.field_write(&site,ty);
        }
        o.cell("stage.init.updated_policy",policy);
        for ty in [rp,w] { o.field_write("stage.init.policy.explicit",ty); }
        for ty in [lp,sp,pp] { o.field_read("stage.init.policy.retained",ty); o.field_write("stage.init.policy.retained",ty); }
        for (field,ty) in [("schema",string),("weights",size_of::<WeightMode>()),("execution",policy),("config",vec),
            ("rows",u),("outputs",u),("source",d),("composition",d),("session",d),("tensors",mt),("norms",mn),("program",d)] {
            o.field_write(&format!("stage.init.manifest.{field}"),ty);
        }
        o.cell("stage.capacity.predicate",b);
        o.ops("stage.capacity.control",&["Operator.ne","Switch","Goto.refuse","Goto.continue","Join"]);
        o.cell("stage.capacity.error",e); o.cell("stage.capacity.outgoing.tx",z);
        o.ops("stage.capacity.error",&["Immediate","ConstructTag.Bounds","ConstructTag.Err"]);
        o.field_write("stage.capacity.error.payload",e); o.ops("stage.capacity.outgoing",&["Return"]);
        o.cell("stage.success.aggregate",g); o.cell("stage.success.outgoing.tx",z);
        for ty in [m,q,q] { o.field_write("stage.success.fields",ty); }
        o.field_write("stage.success.ok",g); o.ops("stage.success",&["ConstructTag.Ok","Return"]);
        let a = size_of::<&mut RawHeaderStage>();
        let dm = size_of::<&mut Manifest>(); let dq = size_of::<&mut OwnedExternalCharge>();
        for (site,ty) in [("arg",a),("formal",a),("manifest.bridge",dm),("manifest_charge.bridge",dq),("collection_charge.bridge",dq)] {
            o.cell(&format!("stage.default_drop.{site}"),ty);
        }
        for (index,ty) in [dm,dq,dq].into_iter().enumerate() {
            let site = format!("stage.default_drop.field.{index}");
            if index != 0 { o.event(&site,"Read.repeat",a,0); }
            o.ops(&site,&["Project"]); o.event(&site,"Write.old.argument",ty,0);
            o.ops(&site,&["Boundary.old"]); o.helper();
        }
        o.cell("stage.default_drop.unit.tx",size_of::<()>()); o.cell("stage.default_drop.unit.rx",size_of::<()>());
        o.ops("stage.default_drop",&["Return"]); o.helper();
        for (name,ty) in [("bytes",size_of::<&mut Vec<u8>>()),("manifest",dm),("manifest_charge",dq),("collection_charge",dq),
            ("schema_initializer",size_of::<&mut String>()),("tensors_initializer",size_of::<&mut BTreeMap<String,SourceTensor>>()),
            ("norms_initializer",size_of::<&mut crate::replicated_decoder::SourceNorms>())] {
            let site = format!("stage.cleanup.{name}"); o.cell(&site,ty);
            o.event(&site,"Write.old.argument",ty,0); o.ops(&site,&["Boundary.old"]); o.helper();
        }
        o
    }

    fn outer_oracle() -> Oracle {
        let mut o = Oracle::default();
        let (g,p,rp,h,s,r,t,out,e) = (size_of::<GeometryOwner>(),size_of::<HeaderPrepared>(),size_of::<Result<HeaderPrepared,Error>>(),
            size_of::<SourceHeaderEntry>(),size_of::<RawHeaderStage>(),size_of::<Result<RawHeaderStage,Error>>(),
            size_of::<EnergyHeaderState>(),size_of::<EnergyHeaderOutcome>(),size_of::<Error>());
        let (z,b,j,n,u,i,x,w) = (size_of::<[u8;32]>(),size_of::<bool>(),size_of::<u8>(),size_of::<usize>(),size_of::<u64>(),
            size_of::<std::num::TryFromIntError>(),size_of::<Result<usize,std::num::TryFromIntError>>(),size_of::<DecoderWorkload>());
        let geometry_fields = [size_of::<OriginalSourcePlan>(),size_of::<OwnedCharged<json::ImportedValue>>(),
            size_of::<original_source::Limits>(),size_of::<OwnedExternalCharge>(),size_of::<OwnedBudget>()];
        let stage_fields = [size_of::<Manifest>(),size_of::<OwnedExternalCharge>(),size_of::<OwnedExternalCharge>()];
        o.construct("outer.prepare.geometry",g,&geometry_fields);
        o.construct("outer.prepare.brand",p,&[g]); o.construct("outer.prepare.result",rp,&[p]);
        o.outward("outer.prepare.return",rp);
        o.formal("outer.begin.self",p);
        for site in ["outer.begin.session","outer.begin.source","outer.begin.composition"] { o.formal(site,z); }
        o.ops("outer.begin.geometry",&["Project"]); o.transfer("outer.begin.geometry",g); o.helper();
        for name in ["session","source","composition"] {
            let before = (o.k,o.v,o.p,o.s);
            let site = format!("outer.identity.{name}"); o.helper(); o.ops(&site,&["Immediate.array.literal"]);
            o.event(&site,"Live.accumulator",0,b); o.ops(&site,&["Immediate.true"]); o.event(&site,"Write.accumulator",b,0);
            for index in 0..32 {
                let site = format!("{site}.byte.{index}");
                o.event(&site,"Live.predicate",0,b); o.ops(&site,&["Project.byte"]); o.event(&site,"Read.byte",j,0);
                o.ops(&site,&["Immediate.zero","Compare"]); o.event(&site,"Write.predicate",b,0);
                o.event(&site,"Read.accumulator",b,0); o.event(&site,"Read.predicate",b,0);
                o.ops(&site,&["And"]); o.event(&site,"Write.accumulator",b,0); o.event(&site,"Dead.predicate",b,0);
            }
            o.event(&site,"Live.result",0,b); o.event(&site,"Read.accumulator",b,0); o.event(&site,"Write.result",b,0);
            o.event(&site,"Dead.accumulator",b,0);
            o.event(&site,"Read.condition",b,0); o.ops(&site,&["Switch","Join"]); o.event(&site,"Dead.result",b,0);
            assert_eq!((o.k-before.0,o.v-before.1),(1,364));
        }
        // Actual seven-edge getter. Only inaccessible nominal layouts come from
        // original_source's literal sizeof array; no copied production formula.
        let (ro,ra,rc,rx,rl,rd,rf,opt,msg,arc,lock) =
            (size_of::<&OriginalSourcePlan>(),WL[1],WL[2],WL[3],WL[4],WL[5],WL[6],WL[7],size_of::<&'static str>(),WL[9],WL[10]);
        let start_v = o.v;
        for (site,args,result) in [
            ("workload.getter",vec![ro],w),("workload.arc.deref",vec![ra],rc),
            ("workload.context.payload",vec![rc],rx),("workload.context.deref",vec![rx],rf),
            ("workload.configured.get",vec![rl],opt),("workload.expect",vec![opt,msg],rd),
            ("workload.configured.payload",vec![rd],rf),
        ] {
            for (index,arg) in args.into_iter().enumerate() { o.formal(&format!("{site}.arg.{index}"),arg); }
            o.returned(site,result); o.helper();
        }
        o.ops("workload.outer.receiver",&["Project"]); o.event("workload.outer.receiver","Write.borrow",ro,0);
        o.event("workload.getter.body","Read.receiver",ro,0); o.ops("workload.getter.body",&["Project.inner"]);
        o.event("workload.getter.body","Write.arc.receiver",ra,0); o.event("workload.getter.body","Read.configured",rf,0);
        o.ops("workload.getter.body",&["Project.workload"]); o.event("workload.getter.body","Write.workload",w,0);
        o.event("workload.arc.body","Read.receiver",ra,0); o.event("workload.arc.body","Read.arc",arc,0);
        o.ops("workload.arc.body",&["Project","Borrow"]); o.event("workload.arc.body","Write.borrow",rc,0);
        for (site,a,b) in [("workload.context.payload.body",rc,rx),("workload.configured.receiver",rx,rl),
            ("workload.configured.payload.body",rd,rf)] {
            o.event(site,"Read.receiver",a,0); o.ops(site,&["Project"]); o.event(site,"Write.borrow",b,0);
        }
        o.dispatch("workload.once_lock",lock); o.field_read("workload.once_lock.payload",rd);
        o.ops("workload.once_lock",&["ConstructTag.Some"]); o.event("workload.once_lock","Write.option",opt,0);
        o.ops("workload.once_lock",&["Goto.some","Goto.none","Join"]);
        o.dispatch("workload.expect.body",opt); o.field_read("workload.expect.payload",rd);
        o.event("workload.expect.body","Write.borrow",rd,0); o.ops("workload.expect.body",&["Goto.some","Join"]);
        let message_start = (o.k,o.v,o.p,o.s);
        o.ops("workload.expect.message",&["Immediate.private configured plan invariant"]);
        assert_eq!((o.k-message_start.0,o.v-message_start.1,o.p-message_start.2,o.s-message_start.3),(0,1,0,0));
        assert_eq!(o.v-start_v,206);
        for name in ["rows","outputs"] {
            let before = (o.k,o.v,o.p,o.s);
            let site = format!("outer.convert.{name}"); o.ops(&site,&["Project.workload.field"]); o.formal(&site,u); o.helper();
            o.event(&site,"Live.predicate",0,b); o.ops(&site,&["Immediate.usize.max"]); o.event(&site,"Read.input",u,0);
            o.ops(&site,&["Compare"]); o.event(&site,"Write.predicate",b,0); o.event(&site,"Read.predicate",b,0); o.ops(&site,&["Switch"]);
            o.event(&site,"Live.numeric.destination",0,n); o.event(&site,"Read.input",u,0);
            o.ops(&site,&["Cast"]); o.event(&site,"Write.numeric.destination",n,0);
            o.construct(&format!("{site}.ok"),x,&[n]); o.immediate(&format!("{site}.error"),i);
            o.construct(&format!("{site}.err"),x,&[i]);
            o.event(&site,"Dead.predicate",b,0); o.event(&site,"Dead.numeric.destination",n,0);
            o.outward(&format!("{site}.result.rx"),x); o.dispatch(&format!("{site}.match"),x);
            o.ops(&site,&["Project.ok.payload"]); o.transfer(&format!("{site}.value.pattern"),n);
            o.transfer(&format!("{site}.named"),n);
            o.ops(&site,&["Project.err.payload"]); o.transfer(&format!("{site}.wildcard.error.retirement"),i);
            o.ops(&site,&["Goto.primitive.ok","Goto.primitive.err","Join.primitive","Goto.caller.success","Join.caller"]);
            assert_eq!((o.k-before.0,o.v-before.1),(1,75));
        }
        let q = size_of::<&GeometryOwner>();
        o.helper(); o.formal("outer.stage.geometry",q);
        for site in ["outer.stage.rows","outer.stage.outputs"] { o.formal(site,n); }
        for site in ["outer.stage.session","outer.stage.source","outer.stage.composition"] { o.formal(site,z); }
        o.event("outer.stage.borrow","Borrow",q,0); o.transfer("outer.stage.result.rx",r); o.dispatch("outer.stage.match",r);
        o.ops("outer.stage.success",&["Project.payload"]); o.transfer("outer.stage.success.pattern",s); o.transfer("outer.stage.named",s);
        o.ops("outer.stage.error",&["Project.payload"]); o.transfer("outer.stage.error.pattern",e);
        o.ops("outer.stage.match",&["Goto.success","Join"]);
        for (index,ty) in geometry_fields.into_iter().enumerate() {
            let site = format!("outer.commit.geometry.field.{index}"); o.ops(&site,&["Project"]); o.transfer(&site,ty);
        }
        for (index,ty) in stage_fields.into_iter().enumerate() {
            let site = format!("outer.commit.stage.field.{index}"); o.ops(&site,&["Project"]); o.transfer(&site,ty);
        }
        let premise = size_of::<Option<super::super::super::super::raw_owner::TrustedRawPremise>>();
        let directory = size_of::<Option<Arc<snapshot_directory::OwnedSnapshotDirectory>>>();
        let probe = size_of::<Option<DropProbe>>();
        let mut header_fields = vec![premise,size_of::<Manifest>(),directory,geometry_fields[0],geometry_fields[1],geometry_fields[2],
            stage_fields[1],stage_fields[2],geometry_fields[3],geometry_fields[4],b,b];
        // Runtime ordinary test is tau=1; production cfg=0 is source/const-only.
        header_fields.extend([probe,probe,probe]);
        o.construct("outer.commit.header",h,&header_fields);
        for (site,ty) in [("raw_premise.None",premise),("directory.None",directory),("failed.false",b),("candidate.false",b),
            ("header_probe.None",probe),("collection_probe.None",probe),("after_probe.None",probe)] {
            o.immediate(&format!("outer.commit.{site}"),ty);
        }
        o.construct("outer.commit.Ready",t,&[h]); o.construct("outer.commit.outcome",out,&[t]);
        for site in ["identity","rows","outputs","stage"] {
            let site = format!("outer.refused.{site}");
            o.construct(&format!("{site}.state"),t,&[e,g]); o.construct(&format!("{site}.outcome"),out,&[t]);
        }
        for site in ["identity.Binding","rows.Bounds","outputs.Bounds"] { o.immediate(&format!("outer.refused.{site}"),e); }
        for site in ["identity","rows","outputs","stage","ready"] { o.outward(&format!("outer.return.{site}"),out); }
        let (ap,ag,ah,as_,ar,at,ao,ae) = (size_of::<&mut HeaderPrepared>(),size_of::<&mut GeometryOwner>(),size_of::<&mut SourceHeaderEntry>(),
            size_of::<&mut RawHeaderStage>(),size_of::<&mut Result<RawHeaderStage,Error>>(),size_of::<&mut EnergyHeaderState>(),
            size_of::<&mut EnergyHeaderOutcome>(),size_of::<&mut Error>());
        o.forward("outer.drop.prepared",ap,ag);
        o.forward("outer.drop.outcome.state",ao,at); o.dispatch("outer.drop.state.dispatch",t);
        o.forward("outer.drop.state.error",at,ae);
        o.event("outer.drop.state.error","Read.scalar",e,0); o.event("outer.drop.state.error","Dead.scalar",e,0);
        o.forward("outer.drop.state.geometry",at,ag); o.forward("outer.drop.state.header",at,ah);
        o.ops("outer.drop.state.control",&["Goto.ready","Goto.refused","Join"]);
        o.forward("outer.unwind.geometry.local",ag,ag); o.forward("outer.cancel.stage.local",as_,as_);
        o.dispatch("outer.cancel.result.dispatch",r);
        o.forward("outer.cancel.result.stage",ar,as_); o.forward("outer.cancel.result.error",ar,ae);
        o.event("outer.cancel.result.error","Read.scalar",e,0); o.event("outer.cancel.result.error","Dead.scalar",e,0);
        o.ops("outer.cancel.result.control",&["Goto.ok","Goto.err","Join"]);
        o.forward("outer.cancel.header.local",ah,ah);
        o
    }

    #[test]
    fn header_entry_independent_typed_event_oracle() {
        let stage = stage_oracle(); let outer = outer_oracle();
        assert_eq!((stage.k,stage.v),(78,2247));
        assert_eq!((outer.k,outer.v),(24,2001+27));
        assert_eq!((stage.s,stage.p),(HEADER_STAGE_S,HEADER_STAGE_P));
        assert_eq!((outer.s,outer.p),(S_ENTRY,P_ENTRY));
        assert_eq!((stage.k,stage.v),(HEADER_STAGE_K,HEADER_STAGE_V));
        assert_eq!((outer.k,outer.v),(K_ENTRY,V_ENTRY));
        assert_eq!(stage.events.iter().filter(|ev|ev.0.ends_with("stage.outgoing.tx") && ev.1=="Live").count(),8);
        assert_eq!(stage.events.iter().filter(|ev|ev.0=="stage.capacity.outgoing.tx" && ev.1=="Live").count(),1);
        assert_eq!(stage.events.iter().filter(|ev|ev.0=="stage.success.outgoing.tx" && ev.1=="Live").count(),1);
        // Count whole ResultStage cells by semantic endpoint label, not size
        // coincidence with another nominal type or production coefficients.
        let result_cell = |site: &str| site.ends_with("stage.outgoing.tx")
            || site.ends_with("from_residual.tx") || site.ends_with("from_residual.rx")
            || site=="stage.capacity.outgoing.tx" || site=="stage.success.outgoing.tx";
        let mut result_slots = 0usize; let mut result_accesses = 0usize;
        for (site,op,_,_) in &stage.events {
            if result_cell(site) {
                if *op=="Live" { result_slots=result_slots.checked_add(1).unwrap(); }
                if ["Write","Read","Dead"].contains(op) { result_accesses=result_accesses.checked_add(1).unwrap(); }
            }
        }
        assert_eq!((result_slots,result_accesses),(26,78));
        let k = stage.k.checked_add(outer.k).unwrap(); let v = stage.v.checked_add(outer.v).unwrap();
        let p = stage.p.checked_add(outer.p).unwrap(); let s = stage.s.checked_add(outer.s).unwrap();
        let work = k.checked_add(v).unwrap().checked_add(u64::try_from(p).unwrap()).unwrap();
        assert_eq!((k,v),(102,4248+27));
        assert_eq!(work,4350u64.checked_add(27).unwrap().checked_add(u64::try_from(p).unwrap()).unwrap());
        assert_eq!((K_TOTAL,V_TOTAL,P_TOTAL,S_TOTAL,W_TOTAL),(k,v,p,s,work));
        assert_eq!(HEADER_EXTRA_BYTES,ENERGY_RAW_ENTRY_BYTES.checked_add(s).unwrap());
        assert_eq!(HEADER_EXTRA_WORK,ENERGY_RAW_ENTRY_WORK.checked_add(work).unwrap());
        assert_eq!(TAU,1);
    }

    // Remaining unreachable/uninjectable branches are source/typed-oracle only:
    // u64->usize failure on 64-bit; capped metadata/config arithmetic overflow;
    // allocator failure/excess Vec capacity; private configured-invariant panic;
    // interior initializer/default-destructor unwind. No full fixed-constructor
    // one-short injection, physical wipe, compiler lowering or ABI claim.
}
